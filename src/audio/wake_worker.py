"""Continuous Audio Worker Foundation for MAYA.

Coordinates PersistentAudioStream, AudioRingBuffer, and WakeDetector in a
lifecycle-managed background worker thread.

Key Architectural Invariants:
1. Passive Construction: Initializing AudioWakeWorker does NOT load the wake model,
   open audio hardware, or start background threads.
2. Explicit Lifecycle: Worker thread starts ONLY on explicit `start()` and terminates
   on `stop()`. States: STOPPED, STARTING, RUNNING, STOPPING, FAILED.
3. Decoupled Ingestion: Reads chunks from PersistentAudioStream without blocking producers.
4. Ordered Pipeline: Chunks are passed in sequence to AudioRingBuffer then WakeDetector.
5. Discontinuity Enforcement: Tracks generation shifts, sequence gaps, and driver flags.
   Invalidates pre-roll continuity and suppresses false continuous pre-roll windows.
6. Structured Events: Produces immutable WakeWorkerEvent objects containing detected keyword,
   timestamp, generation, sequence, and chronologically ordered pre-roll snapshot.
7. Strict Resource Ownership: Only closes external resources if `owns_resources=True`.
8. Stale Generation Rejection: Events from obsolete generations or post-shutdown frames
   are discarded before delivery.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 4
"""

from dataclasses import dataclass, field
from enum import Enum
import logging
import queue
import threading
import time
from typing import Callable, Optional
import numpy as np

from src.audio.barrier_manager import (
    BarrierAction,
    BarrierManager,
    BarrierMessage,
    BarrierState,
)
from src.audio.persistent_stream import PersistentAudioStream, StreamChunk
from src.audio.ring_buffer import AudioRingBuffer
from src.audio.wake_detector import WakeDetector, WakeDetectorConfig

logger = logging.getLogger("MAYA.AudioWakeWorker")


class WorkerState(Enum):
    """Lifecycle states for the isolated audio wake worker."""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    FAILED = "failed"


class WorkerBarrierState(Enum):
    """Barrier suppression state of the audio wake worker."""
    ACTIVE = "active"
    MUTED = "muted"
    SQUELCHING = "squelching"


@dataclass(frozen=True)
class WakeWorkerEvent:
    """Immutable wake-word detection event produced by the worker.

    Attributes:
        keyword: Detected keyword (e.g., 'MAYA', 'HEY MAYA').
        timestamp: Software processing timestamp (time.time()) when keyword inference
            succeeded. Epistemic Limitation: Does NOT represent hardware ADC capture time.
        generation: Stream epoch generation number when the detection chunk arrived.
        sequence: Stream chunk sequence number within this generation.
        pre_roll_samples: Read-only 1D float32 array containing pre-roll audio prior to detection,
            or None/partial if continuous pre-roll could not be established.
        has_discontinuity: True if a generation shift, sequence gap, driver discontinuity,
            or incomplete pre-roll window occurred prior to this detection event.
    """
    keyword: str
    timestamp: float
    generation: int
    sequence: int
    pre_roll_samples: Optional[np.ndarray] = None
    has_discontinuity: bool = False

    def __post_init__(self):
        """Ensures underlying pre_roll_samples NumPy array is marked read-only."""
        if self.pre_roll_samples is not None and isinstance(self.pre_roll_samples, np.ndarray):
            self.pre_roll_samples.flags.writeable = False


@dataclass
class WorkerMetrics:
    """Diagnostic observability counters for the wake worker."""
    frames_processed: int = 0
    detections_count: int = 0
    discontinuities_handled: int = 0
    errors_count: int = 0
    stale_chunks_dropped: int = 0
    events_emitted: int = 0
    events_dropped: int = 0
    # Barrier Integration Observability Counters (Milestone 7B)
    barrier_requests_received: int = 0
    barrier_requests_rejected: int = 0
    barrier_mutes_acknowledged: int = 0
    barrier_rearms_acknowledged: int = 0
    barrier_errors_count: int = 0
    suppressed_chunks_drained: int = 0
    squelched_chunks_drained: int = 0
    mailbox_overflow_count: int = 0
    discarded_requests_on_shutdown: int = 0


class AudioWakeWorker:
    """Background worker thread coordinating persistent stream, ring buffer, and wake detector."""

    # Valid state transitions
    _VALID_TRANSITIONS = {
        WorkerState.STOPPED: {WorkerState.STARTING},
        WorkerState.STARTING: {WorkerState.RUNNING, WorkerState.FAILED, WorkerState.STOPPING},
        WorkerState.RUNNING: {WorkerState.STOPPING, WorkerState.FAILED},
        WorkerState.STOPPING: {WorkerState.STOPPED, WorkerState.FAILED},
        WorkerState.FAILED: {WorkerState.STARTING, WorkerState.STOPPING, WorkerState.STOPPED},
    }

    def __init__(
        self,
        stream: Optional[PersistentAudioStream] = None,
        ring_buffer: Optional[AudioRingBuffer] = None,
        detector: Optional[WakeDetector] = None,
        on_wake_detected: Optional[Callable[[WakeWorkerEvent], None]] = None,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
        pre_roll_samples: int = 32000,
        owns_resources: bool = False,
        barrier_manager: Optional[BarrierManager] = None,
        capture_accumulator: Optional[object] = None,
    ):
        """Initializes the worker configuration.

        IMPORTANT: Construction does NOT load model weights, open hardware, or start threads.

        Args:
            stream: PersistentAudioStream instance for reading chunks.
            ring_buffer: AudioRingBuffer instance for preserving pre-roll history.
            detector: WakeDetector instance for keyword spotting.
            on_wake_detected: Optional callback invoked when a wake word is detected.
            on_chunk: Optional callback invoked for each valid ingested StreamChunk
                      (e.g., CommandCaptureAccumulator.process_chunk).
            pre_roll_samples: Target pre-roll snapshot length in samples (default 32,000 / 2.0s).
            owns_resources: If True, `close()` closes the injected stream and detector.
                            If False (default), the caller retains ownership.
            barrier_manager: Optional BarrierManager instance for mute/rearm synchronization.
            capture_accumulator: Optional CommandCaptureAccumulator instance canceled on mute.
        """
        self.stream = stream or PersistentAudioStream()
        self.ring_buffer = ring_buffer or AudioRingBuffer()
        self.detector = detector or WakeDetector()
        self.on_wake_detected = on_wake_detected
        self.on_chunk = on_chunk
        self.pre_roll_samples = pre_roll_samples
        self.owns_resources = owns_resources
        self.barrier_manager = barrier_manager
        self.capture_accumulator = capture_accumulator

        # If on_chunk not explicitly provided, wire to capture_accumulator.process_chunk
        if self.on_chunk is None and self.capture_accumulator is not None and hasattr(self.capture_accumulator, "process_chunk"):
            self.on_chunk = self.capture_accumulator.process_chunk

        if self.pre_roll_samples > self.ring_buffer.capacity:
            raise ValueError(
                f"Requested pre_roll_samples ({self.pre_roll_samples}) cannot exceed "
                f"ring buffer capacity ({self.ring_buffer.capacity})."
            )

        # Concurrency & State
        self._lock = threading.RLock()
        self._state = WorkerState.STOPPED
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Thread Run Identification for Stale Run Rejection
        self._run_id: int = 0

        # Event Queue for Consumer Extraction
        self._event_queue: queue.Queue[WakeWorkerEvent] = queue.Queue(maxsize=50)

        # Discontinuity & Generation Tracking
        self._worker_generation: int = 0
        self._last_sequence: Optional[int] = None
        self._pre_roll_valid: bool = False

        # Barrier Protocol & Suppression Tracking (Milestone 7B)
        self._barrier_request_queue: queue.Queue[BarrierMessage] = queue.Queue(maxsize=2)
        self._worker_barrier_state = WorkerBarrierState.ACTIVE
        self._is_suppressed = False
        self._squelch_remaining_samples: int = 0

        # Observability Metrics
        self._metrics = WorkerMetrics()

    @property
    def state(self) -> WorkerState:
        """Returns the current worker lifecycle state."""
        with self._lock:
            return self._state

    @property
    def is_running(self) -> bool:
        """Returns True if the worker loop is actively executing."""
        with self._lock:
            return self._state == WorkerState.RUNNING

    @property
    def barrier_state(self) -> WorkerBarrierState:
        """Returns the current barrier suppression state."""
        with self._lock:
            return self._worker_barrier_state

    @property
    def is_muted(self) -> bool:
        """Returns True if worker is in the MUTED suppression state."""
        with self._lock:
            return self._worker_barrier_state == WorkerBarrierState.MUTED

    @property
    def is_squelching(self) -> bool:
        """Returns True if worker is in the post-rearm SQUELCHING state."""
        with self._lock:
            return self._worker_barrier_state == WorkerBarrierState.SQUELCHING

    @property
    def is_suppressed(self) -> bool:
        """Returns True if wake detection and command capture are currently suppressed."""
        with self._lock:
            return self._is_suppressed

    @property
    def squelch_remaining_samples(self) -> int:
        """Returns remaining squelched samples before transitioning to ACTIVE."""
        with self._lock:
            return self._squelch_remaining_samples

    @property
    def is_pre_roll_valid(self) -> bool:
        """Returns True if clean pre-roll buffer continuity has been established."""
        with self._lock:
            return self._pre_roll_valid

    @property
    def active_generation(self) -> int:
        """Returns the current stream generation synchronized by the worker."""
        with self._lock:
            return self._worker_generation

    @property
    def run_id(self) -> int:
        """Returns the current execution run identifier for thread run isolation."""
        with self._lock:
            return self._run_id

    def get_metrics(self) -> WorkerMetrics:
        """Returns a snapshot copy of current diagnostics counters."""
        with self._lock:
            return WorkerMetrics(
                frames_processed=self._metrics.frames_processed,
                detections_count=self._metrics.detections_count,
                discontinuities_handled=self._metrics.discontinuities_handled,
                errors_count=self._metrics.errors_count,
                stale_chunks_dropped=self._metrics.stale_chunks_dropped,
                events_emitted=self._metrics.events_emitted,
                events_dropped=self._metrics.events_dropped,
                barrier_requests_received=self._metrics.barrier_requests_received,
                barrier_requests_rejected=self._metrics.barrier_requests_rejected,
                barrier_mutes_acknowledged=self._metrics.barrier_mutes_acknowledged,
                barrier_rearms_acknowledged=self._metrics.barrier_rearms_acknowledged,
                barrier_errors_count=self._metrics.barrier_errors_count,
                suppressed_chunks_drained=self._metrics.suppressed_chunks_drained,
                squelched_chunks_drained=self._metrics.squelched_chunks_drained,
                mailbox_overflow_count=self._metrics.mailbox_overflow_count,
                discarded_requests_on_shutdown=self._metrics.discarded_requests_on_shutdown,
            )

    def _set_state(self, new_state: WorkerState):
        """Enforces valid state machine transitions under lock."""
        with self._lock:
            allowed = self._VALID_TRANSITIONS.get(self._state, set())
            if new_state not in allowed:
                raise RuntimeError(
                    f"Illegal state transition from {self._state.value} to {new_state.value}"
                )
            self._state = new_state
            logger.debug(f"AudioWakeWorker transitioned to {new_state.value}.")

    # -------------------------------------------------------------------------
    # Lifecycle Management API
    # -------------------------------------------------------------------------

    def start(self):
        """Starts the background worker thread.

        Initializes the wake detector if needed, sets state to RUNNING,
        and launches the ingestion loop thread.

        Raises:
            RuntimeError: If called when not in STOPPED or FAILED state,
                         or if a previous worker thread is still alive.
        """
        with self._lock:
            if self._state == WorkerState.RUNNING:
                return

            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Cannot start worker while a previous worker thread is still alive.")

            self._set_state(WorkerState.STARTING)

            try:
                # 1. Initialize detector if not already initialized
                if not self.detector.is_initialized:
                    self.detector.initialize()

                # 2. Reset stop event, bump run_id, and initialize generation tracking
                self._stop_event.clear()
                self._run_id += 1
                current_run_id = self._run_id
                self._worker_generation = self.stream.active_generation
                self._last_sequence = None
                self._pre_roll_valid = False

                # Safe Recovery Policy: Drain stale barrier requests left in mailbox
                discarded = 0
                while not self._barrier_request_queue.empty():
                    try:
                        self._barrier_request_queue.get_nowait()
                        discarded += 1
                    except queue.Empty:
                        break
                if discarded > 0:
                    self._metrics.discarded_requests_on_shutdown += discarded
                    logger.warning(f"AudioWakeWorker drained {discarded} stale barrier requests on restart.")

                # Reset detector and ring buffer for clean run isolation
                self.detector.reset()
                self.ring_buffer.reset()

                # Synchronize barrier and suppression state with BarrierManager if attached
                self._synchronize_barrier_state_on_start()

                # 3. Launch worker thread with current run_id
                self._thread = threading.Thread(
                    target=self._run_loop,
                    args=(current_run_id,),
                    name=f"AudioWakeWorkerLoop-{current_run_id}",
                    daemon=True,
                )
                self._thread.start()

                self._set_state(WorkerState.RUNNING)
                logger.info(f"AudioWakeWorker started successfully (run_id={current_run_id}).")

            except Exception as e:
                self._set_state(WorkerState.FAILED)
                logger.error(f"Failed to start AudioWakeWorker: {e}")
                raise RuntimeError(f"Could not start AudioWakeWorker: {e}") from e

    def _synchronize_barrier_state_on_start(self):
        """Synchronizes worker barrier and suppression state with authoritative BarrierManager.

        Executed under self._lock during start(). Enforces safe recovery policy:
        1. If no barrier_manager is attached: starts in ACTIVE, unsuppressed, squelch=0.
        2. If barrier_manager is ACTIVE: starts in ACTIVE, unsuppressed, squelch=0.
        3. If barrier_manager is MUTED: starts in MUTED, suppressed, squelch=0.
        4. If barrier_manager is in an in-flight or failure state (MUTE_PENDING, REARM_PENDING, FAILED):
           fails closed by enforcing MUTED, suppressed, squelch=0 until coordinator explicitly recovers.
        """
        if self.barrier_manager is None:
            self._worker_barrier_state = WorkerBarrierState.ACTIVE
            self._is_suppressed = False
            self._squelch_remaining_samples = 0
            return

        bm_state = self.barrier_manager.state
        if bm_state == BarrierState.ACTIVE:
            self._worker_barrier_state = WorkerBarrierState.ACTIVE
            self._is_suppressed = False
            self._squelch_remaining_samples = 0
            logger.info("AudioWakeWorker synchronized with ACTIVE BarrierManager on start.")
        elif bm_state == BarrierState.MUTED:
            self._worker_barrier_state = WorkerBarrierState.MUTED
            self._is_suppressed = True
            self._squelch_remaining_samples = 0
            logger.info("AudioWakeWorker synchronized with MUTED BarrierManager on start (fail-closed suppression).")
        else:
            # MUTE_PENDING, REARM_PENDING, FAILED, or unexpected in-flight state
            self._worker_barrier_state = WorkerBarrierState.MUTED
            self._is_suppressed = True
            self._squelch_remaining_samples = 0
            logger.warning(
                f"AudioWakeWorker started while BarrierManager is in {bm_state.value} state; "
                f"failing closed to MUTED and suppressed until explicit coordinator recovery."
            )

    def stop(self, timeout: float = 2.0):
        """Stops the background worker thread within a bounded timeout.

        Idempotent: Safe to call repeatedly or when already stopped.

        Args:
            timeout: Maximum seconds to wait for worker thread to join.
        """
        with self._lock:
            if self._state in (WorkerState.STOPPED, WorkerState.STOPPING):
                return

            try:
                self._set_state(WorkerState.STOPPING)
            except RuntimeError:
                # If already in FAILED or terminal state, continue cleanup
                pass

            self._stop_event.set()

            # Drain any pending barrier requests so they are not silently lost
            discarded = 0
            while not self._barrier_request_queue.empty():
                try:
                    req = self._barrier_request_queue.get_nowait()
                    discarded += 1
                    logger.warning(
                        f"AudioWakeWorker shutting down with pending barrier request: "
                        f"{req.action.value} (cid={req.correlation_id})."
                    )
                except queue.Empty:
                    break
            if discarded > 0:
                self._metrics.discarded_requests_on_shutdown += discarded

        # Join outside lock to prevent deadlock with worker thread
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(f"AudioWakeWorker thread did not terminate within {timeout}s.")
                with self._lock:
                    self._set_state(WorkerState.FAILED)
                return

        with self._lock:
            self._thread = None
            if self._state != WorkerState.FAILED:
                self._set_state(WorkerState.STOPPED)
            logger.info("AudioWakeWorker stopped cleanly.")

    def close(self, timeout: float = 2.0):
        """Stops worker and conditionally closes owned underlying resources."""
        self.stop(timeout=timeout)

        with self._lock:
            if self.owns_resources:
                try:
                    self.stream.close()
                except Exception as e:
                    logger.debug(f"Exception closing stream: {e}")

                try:
                    self.detector.close()
                except Exception as e:
                    logger.debug(f"Exception closing detector: {e}")

                try:
                    self.ring_buffer.reset()
                except Exception as e:
                    logger.debug(f"Exception resetting ring buffer: {e}")

            # Drain any unconsumed events
            while not self._event_queue.empty():
                try:
                    self._event_queue.get_nowait()
                except queue.Empty:
                    break

            # Drain any leftover requests in mailbox
            while not self._barrier_request_queue.empty():
                try:
                    self._barrier_request_queue.get_nowait()
                except queue.Empty:
                    break

            logger.info("AudioWakeWorker closed.")

    # -------------------------------------------------------------------------
    # Consumer Event API
    # -------------------------------------------------------------------------

    def get_event(self, timeout: Optional[float] = 0.0) -> Optional[WakeWorkerEvent]:
        """Retrieves the next wake detection event from the worker queue."""
        try:
            if timeout is None or timeout <= 0.0:
                return self._event_queue.get_nowait()
            return self._event_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    # -------------------------------------------------------------------------
    # Barrier Mailbox API (Milestone 7B)
    # -------------------------------------------------------------------------

    def post_barrier_request(self, msg: BarrierMessage) -> bool:
        """Enqueues a BarrierMessage request into the worker's bounded mailbox.

        Thread-safe and non-blocking. Never blocks the caller or the ingestion thread.

        Args:
            msg: The BarrierMessage (MUTE_REQUEST or REARM_REQUEST) to process.

        Returns:
            True if enqueued successfully.
            False if rejected due to full mailbox, invalid state, or stopped worker.

        Raises:
            ValueError: If msg is not a BarrierMessage or has an invalid action.
        """
        if not isinstance(msg, BarrierMessage):
            raise ValueError(f"Expected BarrierMessage, got: {type(msg)}")
        if msg.action not in (BarrierAction.MUTE_REQUEST, BarrierAction.REARM_REQUEST):
            raise ValueError(
                f"Only MUTE_REQUEST and REARM_REQUEST can be posted to worker, got: {msg.action.value}"
            )

        with self._lock:
            if self._state not in (WorkerState.RUNNING, WorkerState.STARTING):
                self._metrics.barrier_requests_rejected += 1
                logger.warning(
                    f"Rejected barrier request {msg.action.value} (cid={msg.correlation_id}): "
                    f"worker is in {self._state.value} state."
                )
                return False

        try:
            self._barrier_request_queue.put_nowait(msg)
            with self._lock:
                self._metrics.barrier_requests_received += 1
            logger.debug(
                f"Enqueued {msg.action.value} (cid={msg.correlation_id}, gen={msg.generation}) in worker mailbox."
            )
            return True
        except queue.Full:
            with self._lock:
                self._metrics.mailbox_overflow_count += 1
                self._metrics.barrier_requests_rejected += 1
            logger.warning(
                f"Barrier request mailbox overflow (maxsize={self._barrier_request_queue.maxsize}); "
                f"rejected {msg.action.value} (cid={msg.correlation_id})."
            )
            return False

    def _process_barrier_mailbox(self) -> Optional[BarrierMessage]:
        """Inspects and processes pending barrier requests in the mailbox.

        Called exclusively by the worker thread.
        Returns:
            BarrierMessage ACK to dispatch outside lock, or None.
        """
        try:
            msg = self._barrier_request_queue.get_nowait()
        except queue.Empty:
            return None

        ack_to_dispatch: Optional[BarrierMessage] = None

        with self._lock:
            # Synchronize with stream generation if stream has advanced
            if hasattr(self.stream, "active_generation") and self.stream.active_generation > self._worker_generation:
                logger.info(
                    f"Worker synchronized generation shift with stream: "
                    f"{self._worker_generation} -> {self.stream.active_generation}"
                )
                self._worker_generation = self.stream.active_generation
                self._last_sequence = None
                self._pre_roll_valid = False
                self._metrics.discontinuities_handled += 1
                self.detector.reset()
                self.ring_buffer.reset()

            # 1. Generation Epoch Validation
            if msg.generation != self._worker_generation:
                self._metrics.barrier_requests_rejected += 1
                logger.warning(
                    f"Worker rejected {msg.action.value} (cid={msg.correlation_id}): "
                    f"request generation {msg.generation} != worker generation {self._worker_generation}."
                )
                return None

            # 2. Action Handling
            if msg.action == BarrierAction.MUTE_REQUEST:
                try:
                    # Enter fail-closed suppression state FIRST before performing remaining work
                    self._worker_barrier_state = WorkerBarrierState.MUTED
                    self._is_suppressed = True
                    self._squelch_remaining_samples = 0

                    # Cancel active command capture session if configured (fail-closed on error)
                    if self.capture_accumulator is not None and hasattr(self.capture_accumulator, "cancel"):
                        self.capture_accumulator.cancel()

                    # Reset wake detector
                    self.detector.reset()

                    # Reset ring buffer and invalidate pre-roll continuity
                    self.ring_buffer.reset()
                    self._pre_roll_valid = False
                    self._last_sequence = None

                    # Construct MUTE_ACK carrying authoritative correlation_id and generation
                    ack_to_dispatch = BarrierMessage(
                        action=BarrierAction.MUTE_ACK,
                        correlation_id=msg.correlation_id,
                        generation=msg.generation,
                        timestamp=time.time(),
                    )
                    self._metrics.barrier_mutes_acknowledged += 1
                    logger.info(
                        f"Worker acknowledged MUTE (cid={msg.correlation_id}, gen={msg.generation})."
                    )

                except Exception as e:
                    self._metrics.barrier_errors_count += 1
                    logger.error(f"Worker failed during MUTE_REQUEST processing: {e}")
                    # Invariant: Never emit ACK if mute operations fail!
                    ack_to_dispatch = None

            elif msg.action == BarrierAction.REARM_REQUEST:
                try:
                    # Reset detector and ring buffer
                    self.detector.reset()
                    self.ring_buffer.reset()
                    self._pre_roll_valid = False
                    self._last_sequence = None

                    # Extract squelch configuration from metadata
                    squelch_ms = 0
                    if msg.metadata:
                        squelch_ms = msg.metadata.get("squelch_ms", 0)

                    sample_rate = 16000
                    if hasattr(self.stream, "config") and hasattr(self.stream.config, "sample_rate"):
                        sample_rate = self.stream.config.sample_rate

                    squelch_samples = int(round(sample_rate * (squelch_ms / 1000.0))) if squelch_ms > 0 else 0

                    if squelch_samples > 0:
                        self._squelch_remaining_samples = squelch_samples
                        self._worker_barrier_state = WorkerBarrierState.SQUELCHING
                        self._is_suppressed = True
                    else:
                        self._squelch_remaining_samples = 0
                        self._worker_barrier_state = WorkerBarrierState.ACTIVE
                        self._is_suppressed = False

                    # Construct REARM_ACK
                    ack_to_dispatch = BarrierMessage(
                        action=BarrierAction.REARM_ACK,
                        correlation_id=msg.correlation_id,
                        generation=msg.generation,
                        timestamp=time.time(),
                    )
                    self._metrics.barrier_rearms_acknowledged += 1
                    logger.info(
                        f"Worker acknowledged REARM (cid={msg.correlation_id}, gen={msg.generation}, "
                        f"squelch_samples={squelch_samples})."
                    )

                except Exception as e:
                    self._metrics.barrier_errors_count += 1
                    logger.error(f"Worker failed during REARM_REQUEST processing: {e}")
                    # Invariant: Never emit ACK if rearm operations fail!
                    ack_to_dispatch = None

        return ack_to_dispatch

    def _dispatch_barrier_ack(self, ack: Optional[BarrierMessage]):
        """Dispatches an acknowledgement to BarrierManager OUTSIDE self._lock."""
        if ack is not None and self.barrier_manager is not None:
            try:
                self.barrier_manager.handle_ack(ack)
            except Exception as e:
                logger.error(f"Exception dispatching barrier ACK to BarrierManager: {e}")

    # -------------------------------------------------------------------------
    # Internal Worker Thread Execution Loop
    # -------------------------------------------------------------------------

    def _run_loop(self, run_id: int):
        """Worker thread main loop."""
        logger.debug(f"AudioWakeWorker loop entered (run_id={run_id}).")

        while not self._stop_event.is_set():
            # Stale run detection: exit immediately if run_id superseded
            if self._run_id != run_id:
                logger.info(f"Terminating stale worker thread (run_id={run_id}, active={self._run_id}).")
                break

            # 1. Process pending mailbox requests before reading chunk
            ack = self._process_barrier_mailbox()
            if ack is not None:
                self._dispatch_barrier_ack(ack)

            try:
                # 2. Read chunk from persistent stream (bounded timeout)
                chunk = self.stream.read_chunk(timeout=0.05)

                # 3. Process pending mailbox requests after reading chunk
                ack = self._process_barrier_mailbox()
                if ack is not None:
                    self._dispatch_barrier_ack(ack)

                if chunk is None:
                    continue

                event_to_dispatch: Optional[WakeWorkerEvent] = None
                chunk_to_forward: Optional[StreamChunk] = None

                with self._lock:
                    if self._run_id != run_id:
                        break

                    # 4. Stream generation shift detection
                    if chunk.generation != self._worker_generation:
                        if chunk.generation < self._worker_generation:
                            # Stale chunk from prior generation -> discard
                            self._metrics.stale_chunks_dropped += 1
                            continue

                        # Forward generation shift (overflow recovery or epoch reset)
                        logger.info(
                            f"Worker generation updated: {self._worker_generation} -> {chunk.generation}"
                        )
                        self._worker_generation = chunk.generation
                        self._last_sequence = None
                        self._pre_roll_valid = False
                        self._metrics.discontinuities_handled += 1
                        self.detector.reset()
                        self.ring_buffer.reset()

                    # 5. Check sequence gap within current generation
                    elif (
                        self._last_sequence is not None
                        and chunk.sequence != self._last_sequence + 1
                    ):
                        logger.warning(
                            f"Worker detected sequence gap: expected {self._last_sequence + 1}, "
                            f"got {chunk.sequence}. Invalidate pre-roll continuity."
                        )
                        self._pre_roll_valid = False
                        self._metrics.discontinuities_handled += 1
                        self.detector.reset()
                        self.ring_buffer.reset()

                    # 6. Check driver discontinuity
                    elif chunk.driver_discontinuity:
                        logger.warning("Worker received chunk with driver discontinuity flag.")
                        self._pre_roll_valid = False
                        self._metrics.discontinuities_handled += 1
                        self.detector.reset()
                        self.ring_buffer.reset()

                    self._last_sequence = chunk.sequence

                    # 7. Barrier State Evaluation: MUTED
                    if self._worker_barrier_state == WorkerBarrierState.MUTED:
                        self._metrics.suppressed_chunks_drained += 1
                        # Continuous draining: persistent queue never overflows,
                        # but detection, callbacks, and pre-roll accumulation are suppressed.
                        continue

                    # 8. Barrier State Evaluation: SQUELCHING
                    if self._worker_barrier_state == WorkerBarrierState.SQUELCHING:
                        chunk_len = len(chunk.data)
                        if self._squelch_remaining_samples >= chunk_len:
                            self._squelch_remaining_samples -= chunk_len
                            self._metrics.squelched_chunks_drained += 1
                            if self._squelch_remaining_samples == 0:
                                self._worker_barrier_state = WorkerBarrierState.ACTIVE
                                self._is_suppressed = False
                                self.ring_buffer.reset()
                                self._pre_roll_valid = False
                                logger.info("Post-rearm squelch completed. Entering ACTIVE listening state.")
                            continue
                        else:
                            # Chunk crosses squelch boundary
                            squelch_cut = self._squelch_remaining_samples
                            self._squelch_remaining_samples = 0
                            self._worker_barrier_state = WorkerBarrierState.ACTIVE
                            self._is_suppressed = False
                            self._metrics.squelched_chunks_drained += 1
                            self.ring_buffer.reset()
                            self._pre_roll_valid = False
                            logger.info("Post-rearm squelch completed at chunk boundary. Entering ACTIVE state.")

                            # Process post-squelch audio slice
                            active_slice = chunk.data[squelch_cut:]
                            self.ring_buffer.write(active_slice, generation=chunk.generation, is_discontinuous=False)
                            det_res = self.detector.process_samples(active_slice)
                            self._metrics.frames_processed += 1
                            if det_res.detected:
                                if (
                                    self._state == WorkerState.RUNNING
                                    and not self._stop_event.is_set()
                                    and self._run_id == run_id
                                ):
                                    event_to_dispatch = self._create_detection_event(
                                        chunk, det_res.keyword, det_res.timestamp
                                    )
                            # Do not forward boundary-crossing chunk to on_chunk to ensure zero squelch leakage
                            chunk_to_forward = None

                    # 9. Barrier State Evaluation: ACTIVE
                    elif self._worker_barrier_state == WorkerBarrierState.ACTIVE:
                        self.ring_buffer.write_chunk(chunk)

                        if not self._pre_roll_valid and self.ring_buffer.available_samples >= self.pre_roll_samples:
                            self._pre_roll_valid = True
                            self.ring_buffer.clear_discontinuity()
                            logger.debug("Pre-roll buffer continuity re-established.")

                        det_res = self.detector.process_samples(chunk.data)
                        self._metrics.frames_processed += 1

                        if det_res.detected:
                            if (
                                self._state == WorkerState.RUNNING
                                and not self._stop_event.is_set()
                                and self._run_id == run_id
                            ):
                                event_to_dispatch = self._create_detection_event(
                                    chunk, det_res.keyword, det_res.timestamp
                                )

                        chunk_to_forward = chunk

                # 10. Dispatch wake callback OUTSIDE self._lock
                if event_to_dispatch is not None:
                    if self.on_wake_detected is not None:
                        try:
                            self.on_wake_detected(event_to_dispatch)
                        except Exception as e:
                            with self._lock:
                                self._metrics.errors_count += 1
                            logger.error(f"Exception in on_wake_detected callback: {e}")

                # 11. Dispatch on_chunk callback OUTSIDE self._lock
                if chunk_to_forward is not None and self.on_chunk is not None:
                    try:
                        self.on_chunk(chunk_to_forward)
                    except Exception as e:
                        with self._lock:
                            self._metrics.errors_count += 1
                        logger.error(f"Exception in on_chunk callback: {e}")

            except Exception as e:
                with self._lock:
                    self._metrics.errors_count += 1
                logger.error(f"Unexpected error in AudioWakeWorker loop: {e}")
                time.sleep(0.01)

        logger.debug(f"AudioWakeWorker loop exited (run_id={run_id}).")

    def _create_detection_event(
        self, chunk: StreamChunk, keyword: str, timestamp: float
    ) -> WakeWorkerEvent:
        """Constructs an immutable WakeWorkerEvent and enqueues it for consumption.

        Called under `self._lock`.
        """
        pre_roll_snapshot: Optional[np.ndarray] = None
        has_disc = not self._pre_roll_valid or self.ring_buffer.has_discontinuity

        if not has_disc and self.ring_buffer.available_samples >= self.pre_roll_samples:
            pre_roll_snapshot = self.ring_buffer.get_snapshot(num_samples=self.pre_roll_samples)
        else:
            # Buffer has fewer samples than target, or experienced a discontinuity.
            # get_snapshot() returns only the continuous samples accumulated since reset.
            pre_roll_snapshot = self.ring_buffer.get_snapshot()

        event = WakeWorkerEvent(
            keyword=keyword,
            timestamp=timestamp,
            generation=chunk.generation,
            sequence=chunk.sequence,
            pre_roll_samples=pre_roll_snapshot,
            has_discontinuity=has_disc,
        )

        self._metrics.detections_count += 1

        # Enqueue event for consumer extraction
        try:
            self._event_queue.put_nowait(event)
            self._metrics.events_emitted += 1
        except queue.Full:
            self._metrics.events_dropped += 1
            logger.warning("WakeWorker event queue full; dropping event.")

        return event
