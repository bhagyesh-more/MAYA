"""MAYA Orchestration State Machine Foundation (Milestone 8A).

Provides explicit lifecycle states, guarded transitions, immutable session identities,
fail-closed readiness evaluation, and stale-event rejection for MAYA audio orchestration.

Safety Invariants:
1. Lock-Check-Update-Unlock-Execute: Orchestrator locks are strictly NEVER held
   across blocking I/O, event waits, thread joins, or external callbacks.
2. Verified Readiness: REARM_ACK transitions exclusively to REARM_SQUELCHING.
   Transition to LISTENING_FOR_WAKE requires verified readiness (squelch completion,
   clean pre-roll accumulation, generation match, and active coordinator).
3. Stale-Event Invalidation: All asynchronous operations are tagged with immutable
   SessionToken. Delayed results from cancelled, superseded, or recovered sessions
   are rejected fail-closed without mutating state.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

logger = logging.getLogger("maya.audio.orchestrator")


# -----------------------------------------------------------------------------
# 1. Explicit Orchestration Lifecycle States
# -----------------------------------------------------------------------------


class OrchestratorState(str, Enum):
    """Explicit lifecycle states for the voice assistant orchestrator.

    REARMING means a rearm request is in-flight.
    REARM_SQUELCHING means the worker acknowledged that squelch suppression is armed,
    but listening readiness (squelch expiration + clean pre-roll) is not yet proven.
    """

    STOPPED = "STOPPED"
    STARTING = "STARTING"
    LISTENING_FOR_WAKE = "LISTENING_FOR_WAKE"
    CAPTURING_COMMAND = "CAPTURING_COMMAND"
    TRANSCRIBING = "TRANSCRIBING"
    PROCESSING_REQUEST = "PROCESSING_REQUEST"
    MUTING = "MUTING"
    MUTED = "MUTED"
    SPEAKING = "SPEAKING"
    REARMING = "REARMING"
    REARM_SQUELCHING = "REARM_SQUELCHING"
    RECOVERING = "RECOVERING"
    FAILED = "FAILED"


# -----------------------------------------------------------------------------
# 2. Orchestration Transition Events
# -----------------------------------------------------------------------------


class OrchestratorEvent(str, Enum):
    """Guarded events that drive orchestrator state transitions."""

    START = "START"
    COMPONENTS_INITIALIZED = "COMPONENTS_INITIALIZED"
    READINESS_CONFIRMED = "READINESS_CONFIRMED"
    WAKE_DETECTED = "WAKE_DETECTED"
    COMMAND_CAPTURED = "COMMAND_CAPTURED"
    COMMAND_TIMEOUT = "COMMAND_TIMEOUT"
    COMMAND_CANCELED = "COMMAND_CANCELED"
    TRANSCRIPTION_ACCEPTED = "TRANSCRIPTION_ACCEPTED"
    TRANSCRIPTION_EMPTY = "TRANSCRIPTION_EMPTY"
    RESPONSE_REQUIRES_SPEECH = "RESPONSE_REQUIRES_SPEECH"
    RESPONSE_COMPLETED_SILENT = "RESPONSE_COMPLETED_SILENT"
    MUTE_ACKNOWLEDGED = "MUTE_ACKNOWLEDGED"
    PLAYBACK_STARTED = "PLAYBACK_STARTED"
    PLAYBACK_FINISHED = "PLAYBACK_FINISHED"
    BARGE_IN_INTERRUPTED = "BARGE_IN_INTERRUPTED"
    REARM_ACKNOWLEDGED = "REARM_ACKNOWLEDGED"
    RECOVERY_INITIATED = "RECOVERY_INITIATED"
    RECOVERY_COMPLETED = "RECOVERY_COMPLETED"
    STOP = "STOP"
    FATAL_ERROR = "FATAL_ERROR"


# -----------------------------------------------------------------------------
# 3. Immutable Session Identity
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionToken:
    """Immutable identity token representing an activation/command lifecycle.

    Guarantees that asynchronous operations (STT, LLM, TTS synthesis) from an
    earlier request, cancelled session, or stale stream generation cannot commit
    state mutations or initiate unwanted speech.
    """

    session_id: int
    stream_generation: int
    worker_run_id: Optional[int] = None
    correlation_id: Optional[int] = None
    created_at_mono: float = field(default_factory=time.monotonic, compare=False)

    def matches_generation(self, generation: int) -> bool:
        """Returns True if the token stream generation matches the provided generation."""
        return self.stream_generation == generation

    def matches_worker_run(self, run_id: Optional[int]) -> bool:
        """Returns True if the worker run ID matches or is unspecified."""
        if self.worker_run_id is None or run_id is None:
            return True
        return self.worker_run_id == run_id


# -----------------------------------------------------------------------------
# 4. Readiness Evaluation
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadinessEvaluation:
    """Diagnostic result of evaluating pipeline listening readiness."""

    ready: bool
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


def evaluate_listening_readiness(
    worker: Any,
    stream: Any,
    barrier_coordinator: Any,
    ring_buffer: Optional[Any] = None,
    detector: Optional[Any] = None,
) -> ReadinessEvaluation:
    """Evaluates whether all preconditions for entering LISTENING_FOR_WAKE are met.

    Fails closed if any dependency is None, any property is unreadable, or any of
    the 10 readiness conditions is not satisfied.

    Conditions verified:
    1. Worker thread is running.
    2. Persistent audio stream is running.
    3. Stream, worker, and barrier coordinator agree on active generation.
    4. Barrier coordinator reports ACTIVE.
    5. Worker suppression is disabled.
    6. Worker squelch is no longer active.
    7. Worker squelch remaining samples == 0.
    8. Detector reset/readiness satisfied (initialized if detector exposed).
    9. Clean pre-roll buffer continuity established and sufficient continuous samples.
    10. No unresolved stream or buffer discontinuity.
    """
    details: Dict[str, Any] = {}

    try:
        # Check dependency presence
        if worker is None:
            return ReadinessEvaluation(False, "Worker dependency is None", details)
        if stream is None:
            return ReadinessEvaluation(False, "Stream dependency is None", details)
        if barrier_coordinator is None:
            return ReadinessEvaluation(False, "Barrier coordinator dependency is None", details)

        # 1. Worker thread running
        worker_running = getattr(worker, "is_running", False)
        details["worker_running"] = worker_running
        if not worker_running:
            return ReadinessEvaluation(False, "Worker thread is not running", details)

        # 2. Stream running
        stream_running = getattr(stream, "is_running", False)
        details["stream_running"] = stream_running
        if not stream_running:
            return ReadinessEvaluation(False, "Audio stream is not running", details)

        # 3. Generation agreement
        stream_gen = getattr(stream, "active_generation", None)
        worker_gen = getattr(worker, "active_generation", None)
        coord_gen = getattr(barrier_coordinator, "active_generation", None)
        details["stream_gen"] = stream_gen
        details["worker_gen"] = worker_gen
        details["coord_gen"] = coord_gen

        if stream_gen is None or worker_gen is None or coord_gen is None:
            return ReadinessEvaluation(
                False, "Active generation is not exposed across all components", details
            )
        if not (stream_gen == worker_gen == coord_gen):
            return ReadinessEvaluation(
                False,
                f"Generation mismatch: stream={stream_gen}, worker={worker_gen}, coordinator={coord_gen}",
                details,
            )

        # 4. Barrier coordinator ACTIVE
        coord_active = getattr(barrier_coordinator, "is_active", False)
        details["coord_active"] = coord_active
        if not coord_active:
            coord_state = getattr(barrier_coordinator, "state", "unknown")
            return ReadinessEvaluation(
                False, f"Barrier coordinator is not active (state={coord_state})", details
            )

        # 5. Worker suppression disabled
        is_suppressed = getattr(worker, "is_suppressed", True)
        details["is_suppressed"] = is_suppressed
        if is_suppressed:
            return ReadinessEvaluation(False, "Worker is suppressed", details)

        # 6. Squelch not active
        is_squelching = getattr(worker, "is_squelching", True)
        details["is_squelching"] = is_squelching
        if is_squelching:
            return ReadinessEvaluation(False, "Worker is squelching post-rearm", details)

        # 7. Remaining squelch samples == 0
        rem_squelch = getattr(worker, "squelch_remaining_samples", -1)
        details["rem_squelch"] = rem_squelch
        if rem_squelch != 0:
            return ReadinessEvaluation(
                False, f"Worker squelch remaining samples != 0 ({rem_squelch})", details
            )

        # 8. Detector initialized / ready
        det = detector or getattr(worker, "detector", None)
        if det is not None:
            det_initialized = getattr(det, "is_initialized", True)
            details["detector_initialized"] = det_initialized
            if not det_initialized:
                return ReadinessEvaluation(False, "Wake detector is not initialized", details)

        # 9. Clean pre-roll validity
        pre_roll_valid = getattr(worker, "is_pre_roll_valid", False)
        details["pre_roll_valid"] = pre_roll_valid
        if not pre_roll_valid:
            return ReadinessEvaluation(False, "Worker pre-roll buffer is not valid", details)

        rb = ring_buffer or getattr(worker, "ring_buffer", None)
        if rb is not None:
            req_samples = getattr(worker, "pre_roll_samples", 0)
            avail_samples = getattr(rb, "available_samples", 0)
            details["req_pre_roll"] = req_samples
            details["avail_samples"] = avail_samples
            if avail_samples < req_samples:
                return ReadinessEvaluation(
                    False,
                    f"Insufficient pre-roll samples ({avail_samples} < {req_samples})",
                    details,
                )

            # 10. No unresolved discontinuity
            has_discontinuity = getattr(rb, "has_discontinuity", True)
            details["has_discontinuity"] = has_discontinuity
            if has_discontinuity:
                return ReadinessEvaluation(False, "Ring buffer reports discontinuity", details)

        return ReadinessEvaluation(True, "Listening readiness confirmed", details)

    except Exception as exc:
        logger.error(f"Readiness evaluation raised exception: {exc}")
        return ReadinessEvaluation(False, f"Readiness evaluation exception: {exc}", details)


# -----------------------------------------------------------------------------
# 5. Transition Result and Diagnostics
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class TransitionResult:
    """Outcome of a state transition attempt."""

    success: bool
    from_state: OrchestratorState
    to_state: OrchestratorState
    event: OrchestratorEvent
    reason: Optional[str] = None
    session_token: Optional[SessionToken] = None


@dataclass(frozen=True)
class RecoveryEvidence:
    """Authoritative evidence required to transition RECOVERING -> REARM_SQUELCHING."""

    recovered_generation: int
    worker_running: bool
    stream_running: bool
    coordinator_active: bool


# -----------------------------------------------------------------------------
# 6. Safe Orchestration State Machine
# -----------------------------------------------------------------------------


class OrchestratorStateMachine:
    """Thread-safe orchestration state machine governing the voice pipeline lifecycle.

    Strictly adheres to Lock-Check-Update-Unlock-Execute concurrency.
    State transitions are guarded against invalid states, stale session tokens,
    generation desynchronization, and unverified readiness.
    """

    # Primary transition table: Source -> Set of Allowed Destination States
    _ALLOWED_TRANSITIONS: Dict[OrchestratorState, Dict[OrchestratorEvent, OrchestratorState]] = {
        OrchestratorState.STOPPED: {
            OrchestratorEvent.START: OrchestratorState.STARTING,
        },
        OrchestratorState.STARTING: {
            OrchestratorEvent.COMPONENTS_INITIALIZED: OrchestratorState.REARM_SQUELCHING,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.REARM_SQUELCHING: {
            OrchestratorEvent.READINESS_CONFIRMED: OrchestratorState.LISTENING_FOR_WAKE,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.LISTENING_FOR_WAKE: {
            OrchestratorEvent.WAKE_DETECTED: OrchestratorState.CAPTURING_COMMAND,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.CAPTURING_COMMAND: {
            OrchestratorEvent.COMMAND_CAPTURED: OrchestratorState.TRANSCRIBING,
            OrchestratorEvent.COMMAND_TIMEOUT: OrchestratorState.LISTENING_FOR_WAKE,
            OrchestratorEvent.COMMAND_CANCELED: OrchestratorState.LISTENING_FOR_WAKE,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.TRANSCRIBING: {
            OrchestratorEvent.TRANSCRIPTION_ACCEPTED: OrchestratorState.PROCESSING_REQUEST,
            OrchestratorEvent.TRANSCRIPTION_EMPTY: OrchestratorState.LISTENING_FOR_WAKE,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.PROCESSING_REQUEST: {
            OrchestratorEvent.RESPONSE_REQUIRES_SPEECH: OrchestratorState.MUTING,
            OrchestratorEvent.RESPONSE_COMPLETED_SILENT: OrchestratorState.LISTENING_FOR_WAKE,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.MUTING: {
            OrchestratorEvent.MUTE_ACKNOWLEDGED: OrchestratorState.MUTED,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.MUTED: {
            OrchestratorEvent.PLAYBACK_STARTED: OrchestratorState.SPEAKING,
            # If TTS synthesis fails while muted before playback started:
            OrchestratorEvent.REARM_ACKNOWLEDGED: OrchestratorState.REARM_SQUELCHING,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.SPEAKING: {
            OrchestratorEvent.PLAYBACK_FINISHED: OrchestratorState.REARMING,
            OrchestratorEvent.BARGE_IN_INTERRUPTED: OrchestratorState.REARMING,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.REARMING: {
            OrchestratorEvent.REARM_ACKNOWLEDGED: OrchestratorState.REARM_SQUELCHING,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.RECOVERING: {
            OrchestratorEvent.RECOVERY_COMPLETED: OrchestratorState.REARM_SQUELCHING,
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.FATAL_ERROR: OrchestratorState.FAILED,
        },
        OrchestratorState.FAILED: {
            OrchestratorEvent.STOP: OrchestratorState.STOPPED,
            OrchestratorEvent.RECOVERY_INITIATED: OrchestratorState.RECOVERING,
        },
    }

    def __init__(
        self,
        worker: Optional[Any] = None,
        stream: Optional[Any] = None,
        barrier_coordinator: Optional[Any] = None,
        ring_buffer: Optional[Any] = None,
        detector: Optional[Any] = None,
        initial_generation: int = 0,
    ):
        """Initializes the orchestrator state machine.

        Args:
            worker: AudioWakeWorker instance or mock.
            stream: PersistentAudioStream instance or mock.
            barrier_coordinator: BarrierManager instance or mock.
            ring_buffer: AudioRingBuffer instance or mock.
            detector: WakeDetector instance or mock.
            initial_generation: Initial stream generation epoch.
        """
        self.worker = worker
        self.stream = stream
        self.barrier_coordinator = barrier_coordinator
        self.ring_buffer = ring_buffer
        self.detector = detector

        self._lock = threading.RLock()
        self._state: OrchestratorState = OrchestratorState.STOPPED
        self._active_generation: int = initial_generation
        self._active_session_token: Optional[SessionToken] = None
        self._next_session_id: int = 1
        self._active_barrier_correlation_id: Optional[int] = None

        self._listeners: List[
            Callable[[OrchestratorState, OrchestratorState, OrchestratorEvent], None]
        ] = []
        self._history: List[TransitionResult] = []

    # -------------------------------------------------------------------------
    # Properties & State Inspection (Thread-Safe)
    # -------------------------------------------------------------------------

    @property
    def state(self) -> OrchestratorState:
        """Returns the current lifecycle state."""
        with self._lock:
            return self._state

    @property
    def active_generation(self) -> int:
        """Returns the current active generation tracked by the orchestrator."""
        with self._lock:
            return self._active_generation

    @property
    def active_session_token(self) -> Optional[SessionToken]:
        """Returns the current active SessionToken, if any."""
        with self._lock:
            return self._active_session_token

    @property
    def active_barrier_correlation_id(self) -> Optional[int]:
        """Returns the current in-flight barrier correlation ID, if any."""
        with self._lock:
            return self._active_barrier_correlation_id

    def add_listener(
        self,
        callback: Callable[[OrchestratorState, OrchestratorState, OrchestratorEvent], None],
    ):
        """Registers a listener callback invoked on state changes outside lock."""
        with self._lock:
            self._listeners.append(callback)

    def get_history(self) -> List[TransitionResult]:
        """Returns a copy of the transition history."""
        with self._lock:
            return list(self._history)

    # -------------------------------------------------------------------------
    # Session Identity Management
    # -------------------------------------------------------------------------

    def create_session(self, correlation_id: Optional[int] = None) -> SessionToken:
        """Allocates and registers a new active SessionToken under lock.

        Increments the session counter and captures generation and worker run ID.
        """
        with self._lock:
            gen = self._get_current_stream_generation()
            run_id = getattr(self.worker, "run_id", None) if self.worker else None

            token = SessionToken(
                session_id=self._next_session_id,
                stream_generation=gen,
                worker_run_id=run_id,
                correlation_id=correlation_id,
            )
            self._next_session_id += 1
            self._active_session_token = token
            logger.debug(
                f"Created active SessionToken: id={token.session_id}, gen={token.stream_generation}, "
                f"run_id={token.worker_run_id}"
            )
            return token

    def is_current_session(self, token: Optional[SessionToken]) -> bool:
        """Evaluates whether the given token represents the current active session.

        Rejects tokens if:
        - token is None or no session is active.
        - session_id does not match the active session.
        - stream_generation does not match active stream generation.
        - worker_run_id does not match the active worker run ID.
        - state is STOPPED, FAILED, or RECOVERING.
        """
        with self._lock:
            if token is None or self._active_session_token is None:
                return False

            if token.session_id != self._active_session_token.session_id:
                return False

            # Invalidate if current state forbids active sessions
            if self._state in (
                OrchestratorState.STOPPED,
                OrchestratorState.FAILED,
                OrchestratorState.RECOVERING,
            ):
                return False

            # Verify generation freshness
            current_gen = self._get_current_stream_generation()
            if token.stream_generation != current_gen:
                return False

            # Verify worker run freshness if worker is available
            if self.worker is not None and token.worker_run_id is not None:
                current_run_id = getattr(self.worker, "run_id", None)
                if current_run_id is not None and token.worker_run_id != current_run_id:
                    return False

            return True

    def invalidate_active_session(self, reason: str):
        """Explicitly cancels/invalidates the current session token."""
        with self._lock:
            if self._active_session_token is not None:
                logger.info(
                    f"Invalidated active session {self._active_session_token.session_id}: {reason}"
                )
                self._active_session_token = None

    # -------------------------------------------------------------------------
    # Readiness Evaluation Interface
    # -------------------------------------------------------------------------

    def evaluate_readiness(self) -> ReadinessEvaluation:
        """Evaluates listening readiness using current injected components."""
        return evaluate_listening_readiness(
            worker=self.worker,
            stream=self.stream,
            barrier_coordinator=self.barrier_coordinator,
            ring_buffer=self.ring_buffer,
            detector=self.detector,
        )

    # -------------------------------------------------------------------------
    # Guarded State Transitions (Lock-Check-Update-Unlock-Execute)
    # -------------------------------------------------------------------------

    def transition(
        self,
        event: OrchestratorEvent,
        session_token: Optional[SessionToken] = None,
        correlation_id: Optional[int] = None,
        generation: Optional[int] = None,
        recovery_evidence: Optional[RecoveryEvidence] = None,
        reason: Optional[str] = None,
    ) -> TransitionResult:
        """Attempts a guarded transition from the current state.

        Adheres strictly to Lock-Check-Update-Unlock-Execute. All validations,
        guards, and state mutations execute within the critical section.
        Registered listeners are notified after dropping the lock.
        """
        callbacks_to_fire: List[
            Tuple[
                Callable[[OrchestratorState, OrchestratorState, OrchestratorEvent], None],
                OrchestratorState,
                OrchestratorState,
                OrchestratorEvent,
            ]
        ] = []

        with self._lock:
            from_state = self._state
            allowed_events = self._ALLOWED_TRANSITIONS.get(from_state, {})

            # 1. Structural validity check
            if event not in allowed_events:
                err_msg = (
                    f"Illegal transition: event '{event.value}' is not allowed in state '{from_state.value}'. "
                    f"Allowed events: {[e.value for e in allowed_events.keys()]}"
                )
                result = TransitionResult(
                    success=False,
                    from_state=from_state,
                    to_state=from_state,
                    event=event,
                    reason=err_msg,
                    session_token=session_token,
                )
                self._history.append(result)
                logger.warning(err_msg)
                return result

            target_state = allowed_events[event]

            # 2. Guard evaluation based on specific event
            guard_ok, guard_err = self._evaluate_transition_guards(
                event=event,
                from_state=from_state,
                target_state=target_state,
                session_token=session_token,
                correlation_id=correlation_id,
                generation=generation,
                recovery_evidence=recovery_evidence,
            )

            if not guard_ok:
                err_msg = f"Guard rejected transition '{from_state.value}' -> '{target_state.value}' on '{event.value}': {guard_err}"
                result = TransitionResult(
                    success=False,
                    from_state=from_state,
                    to_state=from_state,
                    event=event,
                    reason=err_msg,
                    session_token=session_token,
                )
                self._history.append(result)
                logger.warning(err_msg)
                return result

            # 3. Apply state mutations under lock
            self._apply_transition_effects(
                event=event,
                from_state=from_state,
                target_state=target_state,
                session_token=session_token,
                correlation_id=correlation_id,
                generation=generation,
                recovery_evidence=recovery_evidence,
            )

            self._state = target_state
            result = TransitionResult(
                success=True,
                from_state=from_state,
                to_state=target_state,
                event=event,
                reason=reason,
                session_token=self._active_session_token,
            )
            self._history.append(result)
            logger.info(
                f"Orchestrator state transition: {from_state.value} -> {target_state.value} "
                f"[{event.value}]"
            )

            # Queue listeners to fire outside lock
            for cb in self._listeners:
                callbacks_to_fire.append((cb, from_state, target_state, event))

        # 4. Execute callbacks outside lock
        for cb, f_st, t_st, ev in callbacks_to_fire:
            try:
                cb(f_st, t_st, ev)
            except Exception as cb_exc:
                logger.error(f"Exception in state change listener: {cb_exc}")

        return result

    # -------------------------------------------------------------------------
    # Transition Guard Implementations (Internal, Under Lock)
    # -------------------------------------------------------------------------

    def _evaluate_transition_guards(
        self,
        event: OrchestratorEvent,
        from_state: OrchestratorState,
        target_state: OrchestratorState,
        session_token: Optional[SessionToken],
        correlation_id: Optional[int],
        generation: Optional[int],
        recovery_evidence: Optional[RecoveryEvidence],
    ) -> Tuple[bool, Optional[str]]:
        """Evaluates domain guards for a candidate transition under lock."""

        # Guard: READINESS_CONFIRMED -> LISTENING_FOR_WAKE
        if event == OrchestratorEvent.READINESS_CONFIRMED:
            evaluation = self.evaluate_readiness()
            if not evaluation.ready:
                return False, f"Listening readiness check failed: {evaluation.reason}"

        # Guard: WAKE_DETECTED -> CAPTURING_COMMAND
        elif event == OrchestratorEvent.WAKE_DETECTED:
            # Wake detection requires generation alignment
            current_gen = self._get_current_stream_generation()
            if generation is not None and generation != current_gen:
                return False, f"Wake event generation {generation} != active {current_gen}"

        # Guard: Session-token protected events
        elif event in (
            OrchestratorEvent.COMMAND_CAPTURED,
            OrchestratorEvent.COMMAND_TIMEOUT,
            OrchestratorEvent.COMMAND_CANCELED,
            OrchestratorEvent.TRANSCRIPTION_ACCEPTED,
            OrchestratorEvent.TRANSCRIPTION_EMPTY,
            OrchestratorEvent.RESPONSE_REQUIRES_SPEECH,
            OrchestratorEvent.RESPONSE_COMPLETED_SILENT,
            OrchestratorEvent.PLAYBACK_STARTED,
            OrchestratorEvent.PLAYBACK_FINISHED,
            OrchestratorEvent.BARGE_IN_INTERRUPTED,
        ):
            if session_token is None:
                return False, f"SessionToken required for event {event.value}"
            if not self.is_current_session(session_token):
                return False, f"Stale or invalid SessionToken (session_id={session_token.session_id})"

        # Guard: MUTE_ACKNOWLEDGED -> MUTED
        elif event == OrchestratorEvent.MUTE_ACKNOWLEDGED:
            if correlation_id is None:
                return False, "correlation_id required for MUTE_ACKNOWLEDGED"
            if self._active_barrier_correlation_id != correlation_id:
                return (
                    False,
                    f"Mute correlation_id mismatch: expected {self._active_barrier_correlation_id}, "
                    f"got {correlation_id}",
                )
            if generation is not None:
                current_gen = self._get_current_stream_generation()
                if generation != current_gen:
                    return False, f"Mute ACK generation mismatch: expected {current_gen}, got {generation}"

        # Guard: REARM_ACKNOWLEDGED -> REARM_SQUELCHING
        elif event == OrchestratorEvent.REARM_ACKNOWLEDGED:
            if correlation_id is None:
                return False, "correlation_id required for REARM_ACKNOWLEDGED"
            if self._active_barrier_correlation_id != correlation_id:
                return (
                    False,
                    f"Rearm correlation_id mismatch: expected {self._active_barrier_correlation_id}, "
                    f"got {correlation_id}",
                )
            if generation is not None:
                current_gen = self._get_current_stream_generation()
                if generation != current_gen:
                    return False, f"Rearm ACK generation mismatch: expected {current_gen}, got {generation}"

        # Guard: RECOVERY_COMPLETED -> REARM_SQUELCHING
        elif event == OrchestratorEvent.RECOVERY_COMPLETED:
            if recovery_evidence is None:
                return False, "RecoveryEvidence required to complete recovery"
            if not (recovery_evidence.worker_running and recovery_evidence.stream_running):
                return False, "Recovery evidence shows worker or stream is not running"
            if not recovery_evidence.coordinator_active:
                return False, "Recovery evidence shows barrier coordinator is not active"

        return True, None

    # -------------------------------------------------------------------------
    # Transition Side-Effects (Internal, Under Lock)
    # -------------------------------------------------------------------------

    def _apply_transition_effects(
        self,
        event: OrchestratorEvent,
        from_state: OrchestratorState,
        target_state: OrchestratorState,
        session_token: Optional[SessionToken],
        correlation_id: Optional[int],
        generation: Optional[int],
        recovery_evidence: Optional[RecoveryEvidence],
    ):
        """Applies internal bookkeeping mutations when a transition succeeds."""

        # 1. Wake detection creates new session token
        if event == OrchestratorEvent.WAKE_DETECTED:
            self.create_session()

        # 2. Terminal session events invalidate the active session
        elif event in (
            OrchestratorEvent.COMMAND_TIMEOUT,
            OrchestratorEvent.COMMAND_CANCELED,
            OrchestratorEvent.TRANSCRIPTION_EMPTY,
            OrchestratorEvent.RESPONSE_COMPLETED_SILENT,
            OrchestratorEvent.STOP,
            OrchestratorEvent.FATAL_ERROR,
            OrchestratorEvent.RECOVERY_INITIATED,
        ):
            self._active_session_token = None
            self._active_barrier_correlation_id = None

        # 3. Barrier correlation tracking
        elif event == OrchestratorEvent.RESPONSE_REQUIRES_SPEECH:
            # Arm expected correlation_id if provided
            if correlation_id is not None:
                self._active_barrier_correlation_id = correlation_id

        elif event == OrchestratorEvent.PLAYBACK_FINISHED or event == OrchestratorEvent.BARGE_IN_INTERRUPTED:
            # Arm expected rearm correlation_id if provided
            if correlation_id is not None:
                self._active_barrier_correlation_id = correlation_id

        elif event == OrchestratorEvent.MUTE_ACKNOWLEDGED:
            self._active_barrier_correlation_id = None

        elif event == OrchestratorEvent.REARM_ACKNOWLEDGED:
            self._active_barrier_correlation_id = None

        # 4. Recovery completion updates generation
        elif event == OrchestratorEvent.RECOVERY_COMPLETED and recovery_evidence is not None:
            self._active_generation = recovery_evidence.recovered_generation
            self._active_session_token = None
            self._active_barrier_correlation_id = None

    def _get_current_stream_generation(self) -> int:
        """Helper to get stream generation under lock."""
        if self.stream is not None and hasattr(self.stream, "active_generation"):
            return self.stream.active_generation
        return self._active_generation

    # -------------------------------------------------------------------------
    # High-Level Conveniences (Unlock-Execute Discipline)
    # -------------------------------------------------------------------------

    def arm_barrier_correlation(self, correlation_id: int):
        """Registers the expected correlation ID for an upcoming mute or rearm ACK."""
        with self._lock:
            self._active_barrier_correlation_id = correlation_id

    def check_and_transition_readiness(self) -> TransitionResult:
        """Evaluates readiness; if verified, transitions REARM_SQUELCHING -> LISTENING_FOR_WAKE."""
        evaluation = self.evaluate_readiness()
        if evaluation.ready:
            return self.transition(
                OrchestratorEvent.READINESS_CONFIRMED,
                reason=evaluation.reason,
            )
        return TransitionResult(
            success=False,
            from_state=self.state,
            to_state=self.state,
            event=OrchestratorEvent.READINESS_CONFIRMED,
            reason=f"Readiness check not ready: {evaluation.reason}",
        )
