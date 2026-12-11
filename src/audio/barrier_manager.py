"""Mute & Rearm Barrier Protocol Coordinator for MAYA.

Coordinates audio-worker muting and re-arming handshakes around future assistant response
playback using correlated requests and acknowledgements.

Key Architectural Invariants:
1. Isolated Protocol: Standalone synchronization coordinator. Does NOT open audio hardware,
   start background threads, call external APIs, or touch production TTS.
2. Correlated Handshake: Every mute and rearm operation requires an explicit, matching,
   correlated acknowledgement (MUTE_REQUEST -> MUTE_ACK, REARM_REQUEST -> REARM_ACK).
3. Monotonic Correlation IDs: 64-bit signed integer space [1, 2^63 - 1] with documented wrap.
4. Strict Single-Flight Concurrency: Overlapping/concurrent requests are rejected immediately;
   a request is only valid when the state machine permits it.
5. Generation Epoch Isolation: ACKs from obsolete stream generations are rejected as stale.
6. Epistemic Limitation: Software muting suppresses ingestion/keyword detection; does NOT
   guarantee physical hardware power-off or microphone mute.
7. Lock-Free Callback Dispatch: Registered callbacks are invoked outside internal locks to
   guarantee deadlock-free re-entrancy.

Author: Senior Python Audio-Concurrency Engineer
Milestone: Milestone 6
"""

from dataclasses import dataclass, field
from enum import Enum
import logging
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

logger = logging.getLogger("MAYA.BarrierManager")

# Maximum 64-bit signed positive integer ceiling for monotonic correlation IDs
MAX_CORRELATION_ID = (1 << 63) - 1


class BarrierAction(Enum):
    """Protocol actions for audio barrier synchronization."""
    MUTE_REQUEST = "mute_request"
    MUTE_ACK = "mute_ack"
    REARM_REQUEST = "rearm_request"
    REARM_ACK = "rearm_ack"


class BarrierState(Enum):
    """Lifecycle states of the barrier coordinator."""
    ACTIVE = "active"
    MUTE_PENDING = "mute_pending"
    MUTED = "muted"
    REARM_PENDING = "rearm_pending"
    FAILED = "failed"


@dataclass(frozen=True)
class BarrierMessage:
    """Immutable structured message exchanged during mute/rearm barrier handshakes.

    Attributes:
        action: BarrierAction indicating request or acknowledgement type.
        correlation_id: Monotonic positive 64-bit integer correlating request with response.
        generation: Stream generation epoch number when the message was generated.
        timestamp: Monotonic software clock timestamp (time.monotonic()) when message was created.
                   Epistemic Limitation: Software monotonic time; does NOT represent hardware ADC time.
        metadata: Read-only mapping containing additional diagnostic or squelch parameters.
    """
    action: BarrierAction
    correlation_id: int
    generation: int = 0
    timestamp: float = field(default_factory=time.monotonic)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.action, BarrierAction):
            raise ValueError(f"action must be a BarrierAction enum member, got: {type(self.action)}")
        if not isinstance(self.correlation_id, int) or self.correlation_id < 1:
            raise ValueError(f"correlation_id must be a positive integer >= 1, got: {self.correlation_id}")
        if not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError(f"generation must be a non-negative integer, got: {self.generation}")
        if not isinstance(self.timestamp, (int, float)) or self.timestamp < 0.0:
            raise ValueError(f"timestamp must be a non-negative float, got: {self.timestamp}")

        # Enforce physical in-place immutability on metadata via defensive copy and MappingProxyType
        if not isinstance(self.metadata, (dict, Mapping)):
            raise ValueError(f"metadata must be a dictionary or mapping, got: {type(self.metadata)}")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass
class BarrierMetrics:
    """Diagnostic observability counters for barrier protocol operations."""
    mute_requests: int = 0
    mute_acks: int = 0
    rearm_requests: int = 0
    rearm_acks: int = 0
    timeouts_count: int = 0
    mismatched_acks: int = 0
    duplicate_acks: int = 0
    stale_acks: int = 0
    out_of_order_acks: int = 0
    rejected_concurrent_requests: int = 0
    generation_mismatches: int = 0


class BarrierManager:
    """Thread-safe coordinator for correlated mute and re-arm barrier synchronization."""

    def __init__(
        self,
        ack_timeout_sec: float = 1.0,
        initial_generation: int = 0,
        clock_fn: Optional[Callable[[], float]] = None,
        on_state_change: Optional[Callable[[BarrierState, BarrierMessage], None]] = None,
        on_timeout: Optional[Callable[[BarrierAction, int], None]] = None,
    ):
        """Initializes the barrier manager.

        IMPORTANT: Passive construction. Does NOT start threads, allocate devices, or access hardware.

        Args:
            ack_timeout_sec: Maximum seconds to wait for a matching ACK before timing out (default 1.0s).
            initial_generation: Stream generation epoch to track.
            clock_fn: Optional monotonic clock callable returning seconds (defaults to time.monotonic).
            on_state_change: Optional callback invoked when state transitions occur: (new_state, triggering_msg).
            on_timeout: Optional callback invoked when an ACK times out: (pending_action, correlation_id).
        """
        if ack_timeout_sec <= 0.0:
            raise ValueError(f"ack_timeout_sec must be positive, got: {ack_timeout_sec}")
        if initial_generation < 0:
            raise ValueError(f"initial_generation must be non-negative, got: {initial_generation}")

        self.ack_timeout_sec = ack_timeout_sec
        self.clock_fn = clock_fn or time.monotonic
        self.on_state_change = on_state_change
        self.on_timeout = on_timeout

        self._lock = threading.RLock()
        self._state = BarrierState.ACTIVE
        self._generation = initial_generation

        # Monotonic correlation ID sequence counter
        self._next_correlation_id: int = 1

        # Pending Handshake Tracking
        self._active_request: Optional[BarrierMessage] = None
        self._pending_since: Optional[float] = None
        self._last_acknowledged_id: Optional[int] = None

        # Observability Metrics
        self._metrics = BarrierMetrics()

    # -------------------------------------------------------------------------
    # Properties & State Inspection
    # -------------------------------------------------------------------------

    @property
    def state(self) -> BarrierState:
        """Returns the current lifecycle state of the barrier."""
        with self._lock:
            return self._state

    @property
    def is_active(self) -> bool:
        """Returns True if worker is unmuted and actively processing audio."""
        with self._lock:
            return self._state == BarrierState.ACTIVE

    @property
    def is_muted(self) -> bool:
        """Returns True if worker is confirmed muted/suppressed."""
        with self._lock:
            return self._state == BarrierState.MUTED

    @property
    def active_correlation_id(self) -> Optional[int]:
        """Returns the correlation ID of the pending request, if any."""
        with self._lock:
            return self._active_request.correlation_id if self._active_request else None

    @property
    def generation(self) -> int:
        """Returns the tracked active generation epoch."""
        with self._lock:
            return self._generation

    def get_metrics(self) -> BarrierMetrics:
        """Returns a snapshot copy of current protocol metrics."""
        with self._lock:
            return BarrierMetrics(
                mute_requests=self._metrics.mute_requests,
                mute_acks=self._metrics.mute_acks,
                rearm_requests=self._metrics.rearm_requests,
                rearm_acks=self._metrics.rearm_acks,
                timeouts_count=self._metrics.timeouts_count,
                mismatched_acks=self._metrics.mismatched_acks,
                duplicate_acks=self._metrics.duplicate_acks,
                stale_acks=self._metrics.stale_acks,
                out_of_order_acks=self._metrics.out_of_order_acks,
                rejected_concurrent_requests=self._metrics.rejected_concurrent_requests,
                generation_mismatches=self._metrics.generation_mismatches,
            )

    # -------------------------------------------------------------------------
    # Request Initiation API
    # -------------------------------------------------------------------------

    def update_generation(self, new_generation: int):
        """Updates the tracked stream generation epoch under lock.

        Args:
            new_generation: Non-negative integer. Must be >= current generation.

        Raises:
            ValueError: If new_generation is negative or decrements active generation.
        """
        if not isinstance(new_generation, int) or new_generation < 0:
            raise ValueError(f"new_generation must be a non-negative integer, got: {new_generation}")
        with self._lock:
            if new_generation < self._generation:
                raise ValueError(
                    f"Cannot decrement generation from {self._generation} to {new_generation}"
                )
            self._generation = new_generation
            logger.info(f"BarrierManager generation updated to {new_generation}.")

    def request_mute(
        self,
        generation: Optional[int] = None,
        metadata: Optional[dict] = None,
    ) -> BarrierMessage:
        """Issues a MUTE_REQUEST to signal the audio worker to suppress ingestion.

        Concurrency Rule:
        Strict single-flight. Only valid when state is ACTIVE. Concurrent or overlapping
        requests are rejected with RuntimeError.

        Args:
            generation: Optional stream generation override; defaults to active generation.
            metadata: Optional dictionary with diagnostic context or squelch parameters.

        Returns:
            The issued immutable BarrierMessage.

        Raises:
            RuntimeError: If called when not in ACTIVE state.
            OverflowError: If correlation ID space is exhausted.
        """
        callback_to_fire = None
        req_msg = None

        with self._lock:
            if self._state != BarrierState.ACTIVE:
                self._metrics.rejected_concurrent_requests += 1
                raise RuntimeError(
                    f"Cannot issue MUTE_REQUEST while in {self._state.value} state. "
                    f"MUTE_REQUEST is only valid from ACTIVE."
                )

            gen = generation if generation is not None else self._generation
            self._generation = gen
            cid = self._allocate_correlation_id()
            now = self.clock_fn()

            req_msg = BarrierMessage(
                action=BarrierAction.MUTE_REQUEST,
                correlation_id=cid,
                generation=gen,
                timestamp=now,
                metadata=metadata or {},
            )

            self._active_request = req_msg
            self._pending_since = now
            self._state = BarrierState.MUTE_PENDING
            self._metrics.mute_requests += 1

            logger.info(f"BarrierManager issued MUTE_REQUEST (cid={cid}, gen={gen}).")
            if self.on_state_change is not None:
                callback_to_fire = (self.on_state_change, self._state, req_msg)

        # Dispatch callback outside lock
        if callback_to_fire:
            cb, st, msg = callback_to_fire
            try:
                cb(st, msg)
            except Exception as e:
                logger.error(f"Exception in on_state_change callback: {e}")

        return req_msg

    def request_rearm(
        self,
        generation: Optional[int] = None,
        metadata: Optional[dict] = None,
    ) -> BarrierMessage:
        """Issues a REARM_REQUEST to signal the audio worker to resume listening.

        Concurrency Rule:
        Strict single-flight. Only valid when state is MUTED. Concurrent or overlapping
        requests are rejected with RuntimeError.

        Args:
            generation: Optional stream generation override; defaults to active generation.
            metadata: Optional dictionary with diagnostic context or squelch parameters.

        Returns:
            The issued immutable BarrierMessage.

        Raises:
            RuntimeError: If called when not in MUTED state.
            OverflowError: If correlation ID space is exhausted.
        """
        callback_to_fire = None
        req_msg = None

        with self._lock:
            if self._state != BarrierState.MUTED:
                self._metrics.rejected_concurrent_requests += 1
                raise RuntimeError(
                    f"Cannot issue REARM_REQUEST while in {self._state.value} state. "
                    f"REARM_REQUEST is only valid from MUTED."
                )

            gen = generation if generation is not None else self._generation
            self._generation = gen
            cid = self._allocate_correlation_id()
            now = self.clock_fn()

            req_msg = BarrierMessage(
                action=BarrierAction.REARM_REQUEST,
                correlation_id=cid,
                generation=gen,
                timestamp=now,
                metadata=metadata or {},
            )

            self._active_request = req_msg
            self._pending_since = now
            self._state = BarrierState.REARM_PENDING
            self._metrics.rearm_requests += 1

            logger.info(f"BarrierManager issued REARM_REQUEST (cid={cid}, gen={gen}).")
            if self.on_state_change is not None:
                callback_to_fire = (self.on_state_change, self._state, req_msg)

        # Dispatch callback outside lock
        if callback_to_fire:
            cb, st, msg = callback_to_fire
            try:
                cb(st, msg)
            except Exception as e:
                logger.error(f"Exception in on_state_change callback: {e}")

        return req_msg

    # -------------------------------------------------------------------------
    # Acknowledgement Verification API
    # -------------------------------------------------------------------------

    def handle_ack(self, ack_msg: BarrierMessage) -> bool:
        """Validates and applies an acknowledgement message from the audio worker.

        Strict Verification Protocol:
        1. State & Action Matching: MUTE_ACK allowed only in MUTE_PENDING; REARM_ACK only in REARM_PENDING.
        2. Deadline Verification: Late ACKs arriving after ack_timeout_sec are rejected as expired,
           transitioning state to FAILED.
        3. Correlation ID: Must exactly match active_request.correlation_id.
           - Stale/old ID: Rejected.
           - Future/out-of-order ID: Rejected.
           - Duplicate ID (already acknowledged): Rejected.
        4. Generation: Must match the active request's generation epoch. Wrong generation: Rejected.

        Args:
            ack_msg: The received BarrierMessage acknowledgement.

        Returns:
            True if acknowledgement was verified and state advanced.
            False if rejected due to protocol mismatch, expired deadline, stale ID, or duplicate.
        """
        if not isinstance(ack_msg, BarrierMessage):
            logger.warning("Rejected non-BarrierMessage passed to handle_ack.")
            return False

        callback_to_fire = None
        timeout_callback_to_fire = None

        with self._lock:
            # 1. State & Action Matching
            if self._state == BarrierState.MUTE_PENDING:
                expected_action = BarrierAction.MUTE_ACK
                target_state = BarrierState.MUTED
            elif self._state == BarrierState.REARM_PENDING:
                expected_action = BarrierAction.REARM_ACK
                target_state = BarrierState.ACTIVE
            else:
                # Unsolicited ACK received in ACTIVE, MUTED, or FAILED
                if self._last_acknowledged_id is not None and ack_msg.correlation_id == self._last_acknowledged_id:
                    self._metrics.duplicate_acks += 1
                    logger.warning(
                        f"Rejected duplicate ACK (cid={ack_msg.correlation_id}) while in {self._state.value}."
                    )
                else:
                    self._metrics.mismatched_acks += 1
                    logger.warning(
                        f"Rejected unsolicited {ack_msg.action.value} (cid={ack_msg.correlation_id}) "
                        f"while in {self._state.value} state."
                    )
                return False

            if ack_msg.action != expected_action:
                self._metrics.mismatched_acks += 1
                logger.warning(
                    f"Mismatched action: expected {expected_action.value}, got {ack_msg.action.value}."
                )
                return False

            # 2. Deadline Verification (Reject late ACKs)
            now = self.clock_fn()
            if self._pending_since is not None and (now - self._pending_since) >= self.ack_timeout_sec:
                elapsed = now - self._pending_since
                pending_act = self._active_request.action if self._active_request else BarrierAction.MUTE_REQUEST
                pending_cid = self._active_request.correlation_id if self._active_request else 0
                failed_msg = self._active_request

                logger.error(
                    f"Rejected late ACK (cid={ack_msg.correlation_id}): arrived after {elapsed:.3f}s "
                    f"(limit {self.ack_timeout_sec}s) for {pending_act.value}. Transitioning to FAILED."
                )
                self._state = BarrierState.FAILED
                self._metrics.timeouts_count += 1
                self._active_request = None
                self._pending_since = None

                if self.on_timeout is not None:
                    timeout_callback_to_fire = (self.on_timeout, pending_act, pending_cid)
                if self.on_state_change is not None and failed_msg is not None:
                    callback_to_fire = (self.on_state_change, self._state, failed_msg)

                # Return False for late ACK
                drop_late = True
            else:
                drop_late = False

            if drop_late:
                pass  # will dispatch callbacks outside lock below
            else:
                # 3. Correlation ID Verification
                expected_cid = self._active_request.correlation_id if self._active_request else None

                if ack_msg.correlation_id == self._last_acknowledged_id:
                    self._metrics.duplicate_acks += 1
                    logger.warning(f"Rejected duplicate ACK: cid {ack_msg.correlation_id} was already acknowledged.")
                    return False

                if expected_cid is None:
                    self._metrics.mismatched_acks += 1
                    logger.warning(f"No active pending request to match ACK cid {ack_msg.correlation_id}.")
                    return False

                if ack_msg.correlation_id < expected_cid:
                    self._metrics.stale_acks += 1
                    logger.warning(
                        f"Rejected stale ACK: cid {ack_msg.correlation_id} < active {expected_cid}."
                    )
                    return False

                if ack_msg.correlation_id > expected_cid:
                    self._metrics.out_of_order_acks += 1
                    logger.warning(
                        f"Rejected out-of-order ACK: cid {ack_msg.correlation_id} > active {expected_cid}."
                    )
                    return False

                # 4. Generation Verification
                expected_gen = self._active_request.generation if self._active_request else self._generation
                if ack_msg.generation != expected_gen:
                    self._metrics.generation_mismatches += 1
                    logger.warning(
                        f"Rejected wrong-generation ACK: gen {ack_msg.generation} != expected {expected_gen}."
                    )
                    return False

                # 5. Verification Successful -> Advance State
                self._last_acknowledged_id = expected_cid
                self._active_request = None
                self._pending_since = None
                self._state = target_state

                if ack_msg.action == BarrierAction.MUTE_ACK:
                    self._metrics.mute_acks += 1
                    logger.info(f"Barrier confirmed MUTED (cid={ack_msg.correlation_id}).")
                else:
                    self._metrics.rearm_acks += 1
                    logger.info(f"Barrier confirmed ACTIVE (cid={ack_msg.correlation_id}).")

                if self.on_state_change is not None:
                    callback_to_fire = (self.on_state_change, self._state, ack_msg)

        # Dispatch callbacks outside lock
        if timeout_callback_to_fire:
            cb, act, cid = timeout_callback_to_fire
            try:
                cb(act, cid)
            except Exception as e:
                logger.error(f"Exception in on_timeout callback: {e}")

        if callback_to_fire:
            cb, st, msg = callback_to_fire
            try:
                cb(st, msg)
            except Exception as e:
                logger.error(f"Exception in on_state_change callback: {e}")

        return not drop_late

    # -------------------------------------------------------------------------
    # Timeout & Failure Handling
    # -------------------------------------------------------------------------

    def check_timeout(self, current_time: Optional[float] = None) -> bool:
        """Checks whether the currently pending request has exceeded its deadline.

        If expired, transitions state to FAILED and invokes on_timeout callback.

        Args:
            current_time: Optional monotonic timestamp override for deterministic tests.

        Returns:
            True if a timeout occurred and state transitioned to FAILED.
            False if no timeout occurred or no request is pending.
        """
        callback_to_fire = None
        state_callback_to_fire = None

        with self._lock:
            if self._state not in (BarrierState.MUTE_PENDING, BarrierState.REARM_PENDING):
                return False

            if self._pending_since is None:
                return False

            now = current_time if current_time is not None else self.clock_fn()
            elapsed = now - self._pending_since

            if elapsed >= self.ack_timeout_sec:
                pending_action = self._active_request.action if self._active_request else BarrierAction.MUTE_REQUEST
                pending_cid = self._active_request.correlation_id if self._active_request else 0

                logger.error(
                    f"Barrier acknowledgement timeout after {elapsed:.3f}s (limit {self.ack_timeout_sec}s) "
                    f"for {pending_action.value} (cid={pending_cid}). Transitioning to FAILED."
                )

                self._state = BarrierState.FAILED
                self._metrics.timeouts_count += 1
                failed_msg = self._active_request

                if self.on_timeout is not None:
                    callback_to_fire = (self.on_timeout, pending_action, pending_cid)
                if self.on_state_change is not None and failed_msg is not None:
                    state_callback_to_fire = (self.on_state_change, self._state, failed_msg)

        if callback_to_fire is not None:
            cb, act, cid = callback_to_fire
            try:
                cb(act, cid)
            except Exception as e:
                logger.error(f"Exception in on_timeout callback: {e}")

        if state_callback_to_fire is not None:
            cb, st, msg = state_callback_to_fire
            try:
                cb(st, msg)
            except Exception as e:
                logger.error(f"Exception in on_state_change callback on timeout: {e}")

        if callback_to_fire is not None or state_callback_to_fire is not None or self._state == BarrierState.FAILED:
            return True

        return False

    # -------------------------------------------------------------------------
    # Reset & Re-initialization
    # -------------------------------------------------------------------------

    def reset(self, generation: int = 0):
        """Resets the coordinator state to ACTIVE and clears pending handshakes.

        Epistemic Limitation:
        `reset()` resets protocol-level coordinator state and re-arms the correlation ID
        sequence to 1 for the new generation epoch. It does NOT inspect or heal worker
        thread state. The caller/orchestrator must independently ensure the audio worker is
        operational before re-enabling audio processing.

        Args:
            generation: New generation epoch to track (default 0). Must be >= 0.

        Raises:
            ValueError: If generation is negative.
        """
        if generation < 0:
            raise ValueError(f"generation must be non-negative, got: {generation}")

        with self._lock:
            self._state = BarrierState.ACTIVE
            self._generation = generation
            self._active_request = None
            self._pending_since = None
            self._last_acknowledged_id = None
            self._next_correlation_id = 1
            logger.info(f"BarrierManager reset to ACTIVE (gen={generation}, cid reset to 1).")

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------

    def _allocate_correlation_id(self) -> int:
        """Allocates the next monotonic 64-bit correlation ID under lock.

        Fails closed on exhaustion (reaching MAX_CORRELATION_ID).
        """
        if self._next_correlation_id > MAX_CORRELATION_ID:
            self._state = BarrierState.FAILED
            raise OverflowError(
                f"Correlation ID space exhausted (reached MAX_CORRELATION_ID={MAX_CORRELATION_ID}). "
                f"Protocol must be re-epoched via reset()."
            )
        cid = self._next_correlation_id
        self._next_correlation_id += 1
        return cid
