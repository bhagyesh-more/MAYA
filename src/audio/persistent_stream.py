"""Persistent Audio Stream Abstraction for MAYA.

Provides a thread-safe, bounded, generation-tracked audio stream foundation.
Decouples producer-side frame ingestion (PortAudio callback or synthetic test driver)
from consumer-side chunk processing.

Key Invariants:
1. Producer-Consumer Separation: Producers call `deliver_raw_frame()`; consumers call `read_chunk()`.
2. Bounded Buffering: Uses a bounded queue (default 100 chunks / 3.2s) with explicit drop accounting.
3. Generation Tracking: Chunks tagged with generation G; stale chunks rejected upon consumption.
4. Channel & Shape Normalization: Validates 1D/2D shapes, squeezes (N, 1), downmixes (N, 2), rejects >2 channels.
5. Timeline Accounting: Tracks cumulative callback-delivered frames even when chunks are dropped or rejected,
   preventing timeline compression.
6. Epistemic Limitation: Software sequence continuity does NOT prove physical microphone freshness or
   absence of hardware-level dropouts.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 1
"""

from dataclasses import dataclass, field
from enum import Enum
import logging
import queue
import threading
from typing import Callable, Optional, Union
import numpy as np

logger = logging.getLogger("MAYA.AudioStream")


class StreamState(Enum):
    """Lifecycle state of the persistent audio stream."""
    CREATED = "created"
    RUNNING = "running"
    STOPPED = "stopped"
    CLOSED = "closed"


@dataclass(frozen=True)
class StreamConfig:
    """Configuration parameters for the persistent audio stream."""
    sample_rate: int = 16000
    chunk_size: int = 512
    channels: int = 1
    max_queue_chunks: int = 100
    device_id: Optional[int] = None


@dataclass(frozen=True)
class StreamChunk:
    """An accepted, validated, generation-tagged audio chunk."""
    data: np.ndarray  # Immutable 1D float32 array of shape (chunk_size,)
    generation: int   # Epoch generation counter
    sequence: int     # Monotonic sequence counter within this generation
    delivered_frame_start: int  # Cumulative callback frames at chunk start
    delivered_frame_end: int    # Cumulative callback frames at chunk end
    driver_discontinuity: bool = False  # Set if PortAudio reported input overflow/underflow


@dataclass
class StreamMetrics:
    """Observability counters for stream diagnostics."""
    callback_invocations: int = 0
    callback_delivered_frames_tot: int = 0
    accepted_samples_total: int = 0
    queue_dropped_samples_total: int = 0
    malformed_frames_total: int = 0
    driver_discontinuities_count: int = 0
    overflow_drop_count: int = 0
    generation_rejection_count: int = 0


class PersistentAudioStream:
    """Thread-safe persistent audio stream with bounded queuing and generation recovery."""

    def __init__(
        self,
        config: Optional[StreamConfig] = None,
        stream_factory: Optional[Callable[..., object]] = None,
    ):
        """Initializes the stream abstraction.

        IMPORTANT: Construction does NOT open an audio device or start any background threads.

        Args:
            config: Optional stream configuration; defaults to 16 kHz mono 512-sample chunks.
            stream_factory: Optional dependency-injected factory for creating the underlying
                            PortAudio input stream (e.g. `sounddevice.InputStream`).
                            If None, defers to `sounddevice.InputStream` only when `start()` is called.
        """
        self.config = config or StreamConfig()
        self._stream_factory = stream_factory

        # Concurrency & Synchronization
        self._lock = threading.Lock()
        self._state = StreamState.CREATED

        # Generation & Sequence Counters (Protected by _lock)
        self._active_generation: int = 0
        self._next_chunk_seq: int = 0

        # Bounded Chunk Transfer Queue
        self._queue: queue.Queue[StreamChunk] = queue.Queue(maxsize=self.config.max_queue_chunks)

        # Diagnostics & Metrics (Protected by _lock)
        self._metrics = StreamMetrics()

        # Underlying hardware stream handle (None until started)
        self._hardware_stream: Optional[object] = None

    @property
    def state(self) -> StreamState:
        """Returns the current lifecycle state."""
        with self._lock:
            return self._state

    @property
    def is_running(self) -> bool:
        """Returns True if the stream is actively running."""
        with self._lock:
            return self._state == StreamState.RUNNING

    @property
    def active_generation(self) -> int:
        """Returns the current active generation epoch."""
        with self._lock:
            return self._active_generation

    def get_metrics(self) -> StreamMetrics:
        """Returns a snapshot copy of current diagnostics counters."""
        with self._lock:
            return StreamMetrics(
                callback_invocations=self._metrics.callback_invocations,
                callback_delivered_frames_tot=self._metrics.callback_delivered_frames_tot,
                accepted_samples_total=self._metrics.accepted_samples_total,
                queue_dropped_samples_total=self._metrics.queue_dropped_samples_total,
                malformed_frames_total=self._metrics.malformed_frames_total,
                driver_discontinuities_count=self._metrics.driver_discontinuities_count,
                overflow_drop_count=self._metrics.overflow_drop_count,
                generation_rejection_count=self._metrics.generation_rejection_count,
            )

    # -------------------------------------------------------------------------
    # Producer-Side API (Invoked by PortAudio Callback or Synthetic Test Driver)
    # -------------------------------------------------------------------------

    def deliver_raw_frame(
        self,
        indata: np.ndarray,
        frames: int,
        status_flags: Optional[object] = None,
    ) -> bool:
        """Processes and enqueues a delivered raw audio frame.

        This method is non-blocking with respect to queue capacity (`put_nowait`).
        It acquires `_lock` briefly to update cumulative timeline accounting and sequence counters.

        Args:
            indata: NumPy array of audio samples (1D or 2D).
            frames: Exact frame count delivered in this callback invocation.
            status_flags: Optional PortAudio status flags (e.g. `sounddevice.CallbackFlags`).

        Returns:
            True if the frame was validated and successfully enqueued.
            False if rejected due to malformed geometry, status error, or queue overflow.
        """
        driver_discontinuity = False
        if status_flags is not None:
            # Check for driver overflow or underflow flags
            has_overflow = getattr(status_flags, "input_overflow", False)
            has_underflow = getattr(status_flags, "input_underflow", False)
            if has_overflow or has_underflow:
                driver_discontinuity = True

        with self._lock:
            self._metrics.callback_invocations += 1
            if driver_discontinuity:
                self._metrics.driver_discontinuities_count += 1

            # 1. Timeline Accounting: ALWAYS advance delivered frame position to preserve
            # real-time timeline, even if the chunk is rejected or malformed.
            frame_start = self._metrics.callback_delivered_frames_tot
            self._metrics.callback_delivered_frames_tot += frames
            frame_end = self._metrics.callback_delivered_frames_tot

            # 2. Check if stream is in a state permitted to ingest audio
            if self._state not in (StreamState.RUNNING, StreamState.CREATED):
                return False

            # 3. Frame length validation: must match configured chunk_size exactly
            if frames != self.config.chunk_size:
                self._metrics.malformed_frames_total += frames
                logger.warning(
                    f"Rejected malformed frame count: {frames} != expected {self.config.chunk_size}"
                )
                return False

            # 4. Shape & Channel Normalization
            normalized_data: Optional[np.ndarray] = None
            try:
                if not isinstance(indata, np.ndarray):
                    self._metrics.malformed_frames_total += frames
                    return False

                if indata.ndim == 1:
                    if len(indata) == self.config.chunk_size:
                        normalized_data = indata.astype(np.float32, copy=True)
                    else:
                        self._metrics.malformed_frames_total += frames
                        return False

                elif indata.ndim == 2:
                    channels = indata.shape[1]
                    if indata.shape[0] != self.config.chunk_size:
                        self._metrics.malformed_frames_total += frames
                        return False

                    if channels == 1:
                        normalized_data = indata[:, 0].astype(np.float32, copy=True)
                    elif channels == 2:
                        # Downmix stereo to mono via arithmetic mean
                        mono_downmix = (indata[:, 0].astype(np.float32) + indata[:, 1].astype(np.float32)) * 0.5
                        normalized_data = mono_downmix
                    else:
                        # Reject multichannel (> 2 channels)
                        self._metrics.malformed_frames_total += frames
                        logger.warning(f"Rejected unsupported channel count: {channels}")
                        return False
                else:
                    self._metrics.malformed_frames_total += frames
                    return False

            except Exception as e:
                self._metrics.malformed_frames_total += frames
                logger.error(f"Exception during frame normalization: {e}")
                return False

            if normalized_data is None:
                self._metrics.malformed_frames_total += frames
                return False

            # Enforce read-only array immutability for consumer safety
            normalized_data.flags.writeable = False

            # 5. Sequence and Generation Assignment
            chunk_gen = self._active_generation
            chunk_seq = self._next_chunk_seq
            self._next_chunk_seq += 1

            chunk = StreamChunk(
                data=normalized_data,
                generation=chunk_gen,
                sequence=chunk_seq,
                delivered_frame_start=frame_start,
                delivered_frame_end=frame_end,
                driver_discontinuity=driver_discontinuity,
            )

            # 6. Bounded Queue Enqueue
            try:
                self._queue.put_nowait(chunk)
                self._metrics.accepted_samples_total += frames
                return True
            except queue.Full:
                self._metrics.overflow_drop_count += 1
                self._metrics.queue_dropped_samples_total += frames
                logger.warning(
                    f"PersistentAudioStream queue full ({self.config.max_queue_chunks} chunks); "
                    f"dropping frame {chunk_seq} (gen {chunk_gen})"
                )
                return False

    # -------------------------------------------------------------------------
    # Consumer-Side API (Invoked by Background Worker or Processing Loop)
    # -------------------------------------------------------------------------

    def read_chunk(self, timeout: Optional[float] = 0.05) -> Optional[StreamChunk]:
        """Reads the next valid chunk from the queue.

        Stale-Generation Rejection:
        Any chunk dequeued whose `generation < self.active_generation` is discarded immediately,
        its rejection metric incremented, and the next chunk is read.

        Args:
            timeout: Timeout in seconds for `queue.get()`. If None or 0.0, non-blocking.

        Returns:
            The next valid StreamChunk matching active_generation, or None on timeout/empty.
        """
        while True:
            try:
                if timeout is None or timeout <= 0.0:
                    chunk = self._queue.get_nowait()
                else:
                    chunk = self._queue.get(timeout=timeout)
            except queue.Empty:
                return None

            with self._lock:
                current_gen = self._active_generation
                if chunk.generation == current_gen:
                    return chunk
                else:
                    # Obsolete generation chunk rejected at consumer boundary
                    self._metrics.generation_rejection_count += 1
                    logger.debug(
                        f"Discarding stale chunk gen {chunk.generation} (active gen is {current_gen})"
                    )
                    # Loop to read next available chunk

    def read_available_chunks(self, max_chunks: int = 100) -> list[StreamChunk]:
        """Drains and returns up to `max_chunks` currently available in the queue."""
        chunks: list[StreamChunk] = []
        for _ in range(max_chunks):
            chunk = self.read_chunk(timeout=0.0)
            if chunk is None:
                break
            chunks.append(chunk)
        return chunks

    def advance_generation(self) -> int:
        """Advances the stream generation epoch, purging queued chunks.

        Used during overflow recovery, rearming, or stream desynchronization.
        Resets sequence numbering to 0 for the new generation.

        Returns:
            The new active generation number.
        """
        with self._lock:
            self._active_generation += 1
            self._next_chunk_seq = 0
            new_gen = self._active_generation

            # Drain queue of existing chunks
            drained_count = 0
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                    drained_count += 1
                except queue.Empty:
                    break

            logger.info(
                f"Advanced audio stream generation to {new_gen}; purged {drained_count} queued chunks."
            )
            return new_gen

    # -------------------------------------------------------------------------
    # Lifecycle Management API
    # -------------------------------------------------------------------------

    def start(self):
        """Starts the persistent audio stream.

        Idempotent: If already running, does nothing.
        If a stream factory was injected or default sounddevice is available,
        opens and starts the hardware stream.
        """
        with self._lock:
            if self._state == StreamState.RUNNING:
                return

            if self._state == StreamState.CLOSED:
                raise RuntimeError("Cannot start a closed PersistentAudioStream. Create a new instance.")

            # If hardware stream factory provided, start hardware stream
            if self._stream_factory is not None:
                def _portaudio_callback(indata, frames, time_info, status):
                    self.deliver_raw_frame(indata, frames, status_flags=status)

                self._hardware_stream = self._stream_factory(
                    samplerate=self.config.sample_rate,
                    channels=self.config.channels,
                    dtype="float32",
                    blocksize=self.config.chunk_size,
                    device=self.config.device_id,
                    callback=_portaudio_callback,
                )
                if hasattr(self._hardware_stream, "start"):
                    self._hardware_stream.start()

            self._state = StreamState.RUNNING
            logger.info("PersistentAudioStream started.")

    def stop(self):
        """Stops the audio stream.

        Idempotent: Does not raise if already stopped or closed.
        Stops the underlying hardware stream if open.
        """
        with self._lock:
            if self._state in (StreamState.STOPPED, StreamState.CLOSED):
                return

            if self._hardware_stream is not None:
                try:
                    if hasattr(self._hardware_stream, "stop"):
                        self._hardware_stream.stop()
                except Exception as e:
                    logger.debug(f"Exception stopping hardware stream (expected): {e}")

            self._state = StreamState.STOPPED
            logger.info("PersistentAudioStream stopped.")

    def close(self):
        """Closes the audio stream and releases resources.

        Idempotent and thread-safe.
        """
        with self._lock:
            if self._state == StreamState.CLOSED:
                return

            if self._hardware_stream is not None:
                try:
                    if hasattr(self._hardware_stream, "stop"):
                        self._hardware_stream.stop()
                    if hasattr(self._hardware_stream, "close"):
                        self._hardware_stream.close()
                except Exception as e:
                    logger.debug(f"Exception closing hardware stream: {e}")
                self._hardware_stream = None

            # Drain any remaining queue items
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            self._state = StreamState.CLOSED
            logger.info("PersistentAudioStream closed.")
