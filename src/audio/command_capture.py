"""Post-Wake Command Capture Accumulator and Utterance Handoff for MAYA.

Coordinates post-wake audio chunk accumulation, energy-based or VAD speech onset
detection, trailing silence endpointing, duration bounds, and immutable utterance
emission through a bounded transfer queue.

Key Architectural Invariants:
1. Passive Construction: Initializing CommandCaptureAccumulator does NOT start threads,
   open hardware, allocate physical streams, or make network calls.
2. Single-Consumer Ingestion: Chunks are delivered to `process_chunk()` by the single
   audio ingestion thread (e.g. AudioWakeWorker); never creates a competing consumer
   on the stream queue.
3. Separation of Concerns: Wake events and subsequent command audio are distinct concepts.
   Pre-roll audio is stored separately from command audio; never silently stitched across
   a known gap.
4. Strict Discontinuity Latching: Sequence gaps, generation shifts, and driver flags are
   latched onto the final CapturedUtterance.
5. Deterministic State Transitions: States: IDLE, AWAITING_SPEECH, CAPTURING_COMMAND,
   COMPLETED, TIMEOUT, CANCELED.
6. Immutability: Emitted CapturedUtterance instances enforce read-only NumPy arrays
   (`flags.writeable = False`).
7. Bounded Queuing: Output utterance queue is strictly bounded with observable drop metrics.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 5
"""

from dataclasses import dataclass, field
from enum import Enum
import logging
import math
import queue
import threading
import time
from typing import Callable, Optional, Sequence, Union
import numpy as np

from src.audio.persistent_stream import StreamChunk
from src.audio.wake_worker import WakeWorkerEvent

logger = logging.getLogger("MAYA.CommandCapture")


class CaptureState(Enum):
    """Lifecycle states for the command capture accumulator."""
    IDLE = "idle"
    AWAITING_SPEECH = "awaiting_speech"
    CAPTURING_COMMAND = "capturing_command"
    COMPLETED = "completed"
    TIMEOUT = "timeout"
    CANCELED = "canceled"


@dataclass(frozen=True)
class CommandCaptureConfig:
    """Configuration parameters for the post-wake command capture accumulator.

    Default Timings:
        sample_rate: 16,000 Hz.
        chunk_size: 512 samples (32.0 ms @ 16 kHz).
        speech_onset_timeout_sec: 3.008 seconds (94 chunks @ 512 samples).
        trailing_silence_sec: 1.216 seconds (38 chunks @ 512 samples).
        max_utterance_sec: 8.000 seconds (250 chunks @ 512 samples = 128,000 samples).
        max_total_samples: 160,000 samples (10.0 seconds total budget including pre-roll).
    """
    sample_rate: int = 16000
    chunk_size: int = 512
    speech_onset_timeout_sec: float = 3.008
    trailing_silence_sec: float = 1.216
    max_utterance_sec: float = 8.0
    max_total_samples: int = 160000
    speech_onset_threshold: float = 0.015
    silence_threshold: float = 0.008
    queue_maxsize: int = 5

    def __post_init__(self):
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.speech_onset_timeout_sec <= 0.0:
            raise ValueError(f"speech_onset_timeout_sec must be positive, got {self.speech_onset_timeout_sec}")
        if self.trailing_silence_sec <= 0.0:
            raise ValueError(f"trailing_silence_sec must be positive, got {self.trailing_silence_sec}")
        if self.max_utterance_sec < self.trailing_silence_sec:
            raise ValueError(
                f"max_utterance_sec ({self.max_utterance_sec}) must be >= trailing_silence_sec ({self.trailing_silence_sec})"
            )
        if self.max_total_samples <= 0:
            raise ValueError(f"max_total_samples must be positive, got {self.max_total_samples}")
        if self.queue_maxsize <= 0:
            raise ValueError(f"queue_maxsize must be positive, got {self.queue_maxsize}")

    @property
    def speech_onset_timeout_samples(self) -> int:
        """Maximum samples to wait for speech onset before timing out."""
        return int(round(self.speech_onset_timeout_sec * self.sample_rate))

    @property
    def trailing_silence_samples(self) -> int:
        """Consecutive silent samples required to trigger end-of-utterance."""
        return int(round(self.trailing_silence_sec * self.sample_rate))

    @property
    def max_utterance_samples(self) -> int:
        """Maximum samples of command audio before enforcing max duration budget."""
        return int(round(self.max_utterance_sec * self.sample_rate))


@dataclass(frozen=True)
class CapturedUtterance:
    """Immutable audio utterance package produced upon successful command completion.

    Attributes:
        keyword: Detected wake keyword from the triggering WakeWorkerEvent.
        wake_timestamp: Software processing timestamp from the triggering WakeWorkerEvent.
        generation: Stream generation epoch of the capture session.
        start_sequence: First chunk sequence index included in command audio.
        end_sequence: Last chunk sequence index included in command audio.
        command_samples: Read-only 1D float32 array containing post-wake command audio.
        pre_roll_samples: Read-only 1D float32 array containing pre-roll audio, or None.
        has_discontinuity: True if any discontinuity was detected in pre-roll or during capture.
        is_truncated: True if capture terminated due to max_utterance_sec budget limit.
        speech_onset_sample: Sample index within command_samples where speech onset occurred.
        trailing_silence_samples: Trailing silent sample count included at the end of command_samples.
        capture_duration_sec: Duration in seconds of the command_samples array.
    """
    keyword: str
    wake_timestamp: float
    generation: int
    start_sequence: int
    end_sequence: int
    command_samples: np.ndarray
    pre_roll_samples: Optional[np.ndarray] = None
    has_discontinuity: bool = False
    is_truncated: bool = False
    speech_onset_sample: int = 0
    trailing_silence_samples: int = 0
    capture_duration_sec: float = 0.0

    def __post_init__(self):
        """Enforces physical in-place immutability on all stored NumPy arrays."""
        if isinstance(self.command_samples, np.ndarray):
            self.command_samples.flags.writeable = False
        if self.pre_roll_samples is not None and isinstance(self.pre_roll_samples, np.ndarray):
            self.pre_roll_samples.flags.writeable = False

    @property
    def total_samples(self) -> int:
        """Total sample count across pre-roll and command audio."""
        pr = len(self.pre_roll_samples) if self.pre_roll_samples is not None else 0
        return pr + len(self.command_samples)

    def get_combined_audio(self, allow_discontinuous: bool = False) -> np.ndarray:
        """Concatenates pre-roll and command audio into a single read-only array.

        Safety Boundary:
        If `has_discontinuity=True` and `allow_discontinuous=False`, this method raises
        ValueError to prevent silent joining of discontinuous audio across an unknown gap.

        Args:
            allow_discontinuous: If True, permits concatenation even when discontinuity
                                 is flagged. Default is False.

        Returns:
            Immutable 1D float32 NumPy array containing concatenated audio.

        Raises:
            ValueError: If has_discontinuity is True and allow_discontinuous is False.
        """
        if self.has_discontinuity and not allow_discontinuous:
            raise ValueError(
                "Cannot combine audio across known discontinuity without explicit "
                "allow_discontinuous=True. Pre-roll continuity cannot be verified."
            )

        if self.pre_roll_samples is None or len(self.pre_roll_samples) == 0:
            return self.command_samples

        combined = np.concatenate([self.pre_roll_samples, self.command_samples])
        combined.flags.writeable = False
        return combined


@dataclass
class CommandCaptureMetrics:
    """Diagnostic observability counters for the command capture accumulator."""
    utterances_emitted: int = 0
    utterances_dropped: int = 0
    speech_onsets_detected: int = 0
    timeouts_count: int = 0
    discontinuities_handled: int = 0
    chunks_processed: int = 0
    truncations_count: int = 0
    duplicate_wakes_handled: int = 0
    cancellations_count: int = 0


def calculate_rms(samples: np.ndarray) -> float:
    """Calculates root-mean-square energy of 1D float audio samples."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


class CommandCaptureAccumulator:
    """Thread-safe, bounded command-capture accumulator and utterance handoff coordinator.

    Consumes wake events and subsequent audio chunks, detects speech onset and trailing
    silence, and produces immutable CapturedUtterance objects through a bounded queue.
    """

    def __init__(
        self,
        config: Optional[CommandCaptureConfig] = None,
        vad_fn: Optional[Callable[[np.ndarray], bool]] = None,
        on_utterance_captured: Optional[Callable[[CapturedUtterance], None]] = None,
    ):
        """Initializes accumulator configuration.

        IMPORTANT: Construction is passive and has zero hardware or background thread side effects.

        Args:
            config: Optional configuration dataclass; defaults to 16 kHz, 3.008s onset, 1.216s silence.
            vad_fn: Optional dependency-injected speech detector callable `(chunk_data) -> bool`.
                    If None, uses internal RMS energy thresholding.
            on_utterance_captured: Optional callback invoked whenever an utterance is finalized.
        """
        self.config = config or CommandCaptureConfig()
        self.vad_fn = vad_fn
        self.on_utterance_captured = on_utterance_captured

        # Concurrency & Synchronization
        self._lock = threading.RLock()
        self._state = CaptureState.IDLE

        # Active Session Metadata
        self._active_wake_event: Optional[WakeWorkerEvent] = None
        self._active_generation: Optional[int] = None
        self._last_sequence: Optional[int] = None
        self._has_discontinuity: bool = False

        # Accumulation Buffers (list of 1D float32 arrays)
        self._leading_chunks: list[np.ndarray] = []
        self._command_chunks: list[np.ndarray] = []
        self._start_sequence: Optional[int] = None
        self._end_sequence: Optional[int] = None

        # Sample Tracking Counters
        self._samples_awaiting_speech: int = 0
        self._consecutive_silent_samples: int = 0
        self._speech_onset_sample_index: int = 0

        # Bounded Transfer Queue
        self._utterance_queue: queue.Queue[CapturedUtterance] = queue.Queue(
            maxsize=self.config.queue_maxsize
        )

        # Observability Metrics
        self._metrics = CommandCaptureMetrics()

    # -------------------------------------------------------------------------
    # Properties & Observability API
    # -------------------------------------------------------------------------

    @property
    def state(self) -> CaptureState:
        """Returns the current capture lifecycle state."""
        with self._lock:
            return self._state

    @property
    def is_active(self) -> bool:
        """Returns True if accumulator is actively waiting for speech or capturing."""
        with self._lock:
            return self._state in (CaptureState.AWAITING_SPEECH, CaptureState.CAPTURING_COMMAND)

    def get_metrics(self) -> CommandCaptureMetrics:
        """Returns a snapshot copy of diagnostic metrics."""
        with self._lock:
            return CommandCaptureMetrics(
                utterances_emitted=self._metrics.utterances_emitted,
                utterances_dropped=self._metrics.utterances_dropped,
                speech_onsets_detected=self._metrics.speech_onsets_detected,
                timeouts_count=self._metrics.timeouts_count,
                discontinuities_handled=self._metrics.discontinuities_handled,
                chunks_processed=self._metrics.chunks_processed,
                truncations_count=self._metrics.truncations_count,
                duplicate_wakes_handled=self._metrics.duplicate_wakes_handled,
                cancellations_count=self._metrics.cancellations_count,
            )

    # -------------------------------------------------------------------------
    # Consumer Extraction API
    # -------------------------------------------------------------------------

    def get_utterance(self, timeout: Optional[float] = 0.0) -> Optional[CapturedUtterance]:
        """Retrieves the next captured utterance from the bounded output queue.

        Args:
            timeout: Seconds to wait for an utterance. If None or <= 0, non-blocking.

        Returns:
            CapturedUtterance if available, or None on empty/timeout.
        """
        try:
            if timeout is None or timeout <= 0.0:
                return self._utterance_queue.get_nowait()
            return self._utterance_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    # -------------------------------------------------------------------------
    # Ingestion API (Driven by Single Audio Ingestion Thread)
    # -------------------------------------------------------------------------

    def accept_wake_event(self, event: WakeWorkerEvent) -> bool:
        """Accepts a wake-word detection event to initiate or re-anchor capture.

        Thread-safe: Safe to call from worker callback.

        Args:
            event: WakeWorkerEvent produced by AudioWakeWorker.

        Returns:
            True if event was accepted and capture initiated/re-anchored.
            False if rejected (e.g. invalid event or speech capture already in progress).
        """
        if not isinstance(event, WakeWorkerEvent):
            logger.warning("Rejected invalid event passed to accept_wake_event.")
            return False

        with self._lock:
            if self._state == CaptureState.CAPTURING_COMMAND:
                # Speech capture is already underway; ignore duplicate wake trigger
                self._metrics.duplicate_wakes_handled += 1
                logger.info(
                    f"Duplicate wake event '{event.keyword}' ignored; command capture actively in progress."
                )
                return False

            if self._state == CaptureState.AWAITING_SPEECH:
                # User repeated wake word while awaiting speech onset; re-anchor session
                self._metrics.duplicate_wakes_handled += 1
                logger.info(
                    f"Duplicate wake event '{event.keyword}' received while awaiting speech; re-anchoring."
                )
                self._active_wake_event = event
                self._has_discontinuity = self._has_discontinuity or event.has_discontinuity
                self._active_generation = event.generation
                self._last_sequence = event.sequence
                self._leading_chunks.clear()
                self._samples_awaiting_speech = 0
                return True

            # State was IDLE, COMPLETED, TIMEOUT, or CANCELED -> initiate fresh session
            self._active_wake_event = event
            self._active_generation = event.generation
            self._last_sequence = event.sequence
            self._has_discontinuity = event.has_discontinuity
            self._leading_chunks.clear()
            self._command_chunks.clear()
            self._start_sequence = None
            self._end_sequence = None
            self._samples_awaiting_speech = 0
            self._consecutive_silent_samples = 0
            self._speech_onset_sample_index = 0

            self._state = CaptureState.AWAITING_SPEECH
            logger.info(
                f"Command capture initiated on wake '{event.keyword}' "
                f"(gen={event.generation}, seq={event.sequence}, disc={event.has_discontinuity})."
            )
            return True

    def process_chunk(self, chunk: StreamChunk) -> Optional[CapturedUtterance]:
        """Ingests an audio chunk, updating capture state and endpoint detectors.

        Args:
            chunk: StreamChunk delivered by persistent stream worker.

        Returns:
            CapturedUtterance if this chunk completed an utterance, else None.

        Raises:
            ValueError: If chunk is malformed or invalid shape.
        """
        if not isinstance(chunk, StreamChunk):
            raise ValueError(f"Expected StreamChunk instance, got: {type(chunk)}")

        data = chunk.data
        if not isinstance(data, np.ndarray) or data.ndim != 1:
            raise ValueError(f"Chunk data must be 1D NumPy array, got: {getattr(data, 'shape', None)}")

        if len(data) != self.config.chunk_size:
            raise ValueError(
                f"Chunk sample count {len(data)} != configured chunk_size {self.config.chunk_size}"
            )

        with self._lock:
            self._metrics.chunks_processed += 1

            # Ignore chunks if accumulator is idle
            if self._state not in (CaptureState.AWAITING_SPEECH, CaptureState.CAPTURING_COMMAND):
                return None

            # 1. Continuity & Generation Shift Accounting
            if self._active_generation is not None and chunk.generation != self._active_generation:
                logger.warning(
                    f"Discontinuity during capture: generation changed from "
                    f"{self._active_generation} to {chunk.generation}."
                )
                self._has_discontinuity = True
                self._metrics.discontinuities_handled += 1
                self._active_generation = chunk.generation
                self._last_sequence = None

            if (
                self._last_sequence is not None
                and chunk.sequence != self._last_sequence + 1
            ):
                logger.warning(
                    f"Discontinuity during capture: sequence gap (expected "
                    f"{self._last_sequence + 1}, got {chunk.sequence})."
                )
                self._has_discontinuity = True
                self._metrics.discontinuities_handled += 1

            if chunk.driver_discontinuity:
                logger.warning("Discontinuity during capture: driver overflow/underflow flag set.")
                self._has_discontinuity = True
                self._metrics.discontinuities_handled += 1

            self._last_sequence = chunk.sequence
            num_samples = len(data)

            # 2. State-Specific Processing
            if self._state == CaptureState.AWAITING_SPEECH:
                return self._process_awaiting_speech(chunk, data, num_samples)
            elif self._state == CaptureState.CAPTURING_COMMAND:
                return self._process_capturing_command(chunk, data, num_samples)

            return None

    def _process_awaiting_speech(
        self, chunk: StreamChunk, data: np.ndarray, num_samples: int
    ) -> Optional[CapturedUtterance]:
        """Handles chunk processing while in AWAITING_SPEECH state."""
        # Retain leading chunk
        self._leading_chunks.append(data.copy())
        self._samples_awaiting_speech += num_samples

        # Determine speech onset
        is_speech = self._is_speech(data, threshold=self.config.speech_onset_threshold)

        if is_speech:
            # Transition to active command capture
            self._state = CaptureState.CAPTURING_COMMAND
            self._metrics.speech_onsets_detected += 1
            self._start_sequence = chunk.sequence - len(self._leading_chunks) + 1

            # Move all leading chunks into command chunks
            self._command_chunks.extend(self._leading_chunks)
            self._leading_chunks.clear()

            # Record onset position
            self._speech_onset_sample_index = len(self._command_chunks) * self.config.chunk_size - num_samples
            self._consecutive_silent_samples = 0
            logger.info(
                f"Speech onset detected at chunk seq {chunk.sequence} "
                f"(sample offset {self._speech_onset_sample_index})."
            )
            return None

        # Check speech onset timeout deadline
        if self._samples_awaiting_speech >= self.config.speech_onset_timeout_samples:
            self._state = CaptureState.TIMEOUT
            self._metrics.timeouts_count += 1
            logger.info(
                f"Speech onset timeout ({self.config.speech_onset_timeout_sec}s / "
                f"{self._samples_awaiting_speech} samples) exceeded with no speech detected. Discarding."
            )
            self._cleanup_session()
            self._state = CaptureState.IDLE
            return None

        return None

    def _process_capturing_command(
        self, chunk: StreamChunk, data: np.ndarray, num_samples: int
    ) -> Optional[CapturedUtterance]:
        """Handles chunk processing while in CAPTURING_COMMAND state."""
        self._command_chunks.append(data.copy())
        self._end_sequence = chunk.sequence

        is_silent = not self._is_speech(data, threshold=self.config.silence_threshold)

        if is_silent:
            self._consecutive_silent_samples += num_samples
        else:
            self._consecutive_silent_samples = 0

        current_command_samples = len(self._command_chunks) * self.config.chunk_size

        # Condition A: Trailing silence endpoint reached
        if self._consecutive_silent_samples >= self.config.trailing_silence_samples:
            logger.info(
                f"Trailing silence endpoint reached ({self._consecutive_silent_samples} silent samples / "
                f"{self.config.trailing_silence_sec}s). Finalizing utterance."
            )
            return self._finalize_utterance(is_truncated=False)

        # Condition B: Max utterance duration limit reached
        if current_command_samples >= self.config.max_utterance_samples:
            logger.info(
                f"Maximum utterance duration reached ({current_command_samples} samples / "
                f"{self.config.max_utterance_sec}s). Truncating."
            )
            self._metrics.truncations_count += 1
            return self._finalize_utterance(is_truncated=True)

        return None

    def _is_speech(self, data: np.ndarray, threshold: float) -> bool:
        """Determines whether a chunk contains speech using VAD callable or RMS energy."""
        if self.vad_fn is not None:
            try:
                return bool(self.vad_fn(data))
            except Exception as e:
                logger.error(f"Exception in custom VAD function: {e}")
                # Fall back to RMS calculation
        return calculate_rms(data) >= threshold

    def _finalize_utterance(self, is_truncated: bool) -> CapturedUtterance:
        """Assembles, enqueues, and returns the completed immutable CapturedUtterance."""
        if self._command_chunks:
            command_arr = np.concatenate(self._command_chunks)
        else:
            command_arr = np.array([], dtype=np.float32)

        command_arr.flags.writeable = False

        pre_roll = self._active_wake_event.pre_roll_samples if self._active_wake_event else None
        if pre_roll is not None:
            pre_roll.flags.writeable = False

        duration_sec = len(command_arr) / float(self.config.sample_rate)

        utterance = CapturedUtterance(
            keyword=self._active_wake_event.keyword if self._active_wake_event else "",
            wake_timestamp=self._active_wake_event.timestamp if self._active_wake_event else 0.0,
            generation=self._active_generation if self._active_generation is not None else 0,
            start_sequence=self._start_sequence if self._start_sequence is not None else 0,
            end_sequence=self._end_sequence if self._end_sequence is not None else 0,
            command_samples=command_arr,
            pre_roll_samples=pre_roll,
            has_discontinuity=self._has_discontinuity,
            is_truncated=is_truncated,
            speech_onset_sample=self._speech_onset_sample_index,
            trailing_silence_samples=self._consecutive_silent_samples,
            capture_duration_sec=duration_sec,
        )

        self._state = CaptureState.COMPLETED
        self._metrics.utterances_emitted += 1

        # Enqueue for consumer extraction
        try:
            self._utterance_queue.put_nowait(utterance)
        except queue.Full:
            self._metrics.utterances_dropped += 1
            logger.warning("Utterance output queue full; dropping captured utterance.")

        # Dispatch callback outside lock
        if self.on_utterance_captured is not None:
            try:
                self.on_utterance_captured(utterance)
            except Exception as e:
                logger.error(f"Exception in on_utterance_captured callback: {e}")

        # Reset session to IDLE
        self._cleanup_session()
        self._state = CaptureState.IDLE
        return utterance

    def cancel(self):
        """Explicitly cancels active capture and returns to IDLE state."""
        with self._lock:
            if self._state in (CaptureState.AWAITING_SPEECH, CaptureState.CAPTURING_COMMAND):
                self._metrics.cancellations_count += 1
                logger.info("Active command capture canceled.")
            self._state = CaptureState.CANCELED
            self._cleanup_session()
            self._state = CaptureState.IDLE

    def reset(self):
        """Resets all session state, buffers, and unconsumed queue items."""
        with self._lock:
            self._cleanup_session()
            self._state = CaptureState.IDLE
            while not self._utterance_queue.empty():
                try:
                    self._utterance_queue.get_nowait()
                except queue.Empty:
                    break
            logger.debug("CommandCaptureAccumulator reset.")

    def _cleanup_session(self):
        """Clears volatile buffers and session pointers."""
        self._active_wake_event = None
        self._active_generation = None
        self._last_sequence = None
        self._has_discontinuity = False
        self._leading_chunks.clear()
        self._command_chunks.clear()
        self._start_sequence = None
        self._end_sequence = None
        self._samples_awaiting_speech = 0
        self._consecutive_silent_samples = 0
        self._speech_onset_sample_index = 0
