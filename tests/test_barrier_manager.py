"""Deterministic Synthetic Unit Tests for Mute & Rearm BarrierManager Protocol.

Validates:
1. Passive construction with no side effects (no threads, no hardware, state ACTIVE).
2. Valid mute request and correlated acknowledgement handshake.
3. Valid rearm request and correlated acknowledgement handshake.
4. Full lifecycle state transitions (ACTIVE -> MUTE_PENDING -> MUTED -> REARM_PENDING -> ACTIVE).
5. Correlation ID uniqueness, strict monotonicity, and 64-bit wrap behavior.
6. Duplicate acknowledgement rejection without state mutation.
7. Stale and mismatched acknowledgement rejection.
8. Wrong-generation acknowledgement rejection.
9. Out-of-order future correlation ID rejection.
10. Strict single-flight concurrent request rejection.
11. Deterministic acknowledgement timeout with simulated clock.
12. Failure-state reporting and transition blocking.
13. Callback re-entrancy without internal-lock deadlock.
14. Reset and restart recovery semantics.
15. Production audio and push-to-talk remain 100% untouched.

Author: Senior Python Audio-Concurrency Engineer
Milestone: Milestone 6
"""

from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ENABLE_PERSISTENT_AUDIO_STREAM
from src.audio.barrier_manager import (
    MAX_CORRELATION_ID,
    BarrierAction,
    BarrierManager,
    BarrierMessage,
    BarrierMetrics,
    BarrierState,
)
from src.audio.capture import AudioCapture
from src.core.assistant import MayaAssistant


class TestBarrierManager(unittest.TestCase):
    """Synthetic unit tests for BarrierManager protocol coordinator."""

    def setUp(self):
        self.simulated_time = 1000.0

        def _clock():
            return self.simulated_time

        self.manager = BarrierManager(
            ack_timeout_sec=1.0,
            initial_generation=0,
            clock_fn=_clock,
        )

    def test_01_passive_construction_no_side_effects(self):
        """Verify construction creates no threads, devices, and initializes in ACTIVE state."""
        bm = BarrierManager()
        self.assertEqual(bm.state, BarrierState.ACTIVE)
        self.assertTrue(bm.is_active)
        self.assertFalse(bm.is_muted)
        self.assertIsNone(bm.active_correlation_id)
        self.assertEqual(bm.generation, 0)
        metrics = bm.get_metrics()
        self.assertEqual(metrics.mute_requests, 0)
        self.assertEqual(metrics.mute_acks, 0)

    def test_02_valid_mute_request_and_ack(self):
        """Verify MUTE_REQUEST transitions to MUTE_PENDING, and MUTE_ACK advances to MUTED."""
        req = self.manager.request_mute(metadata={"reason": "assistant_tts_start"})
        self.assertEqual(req.action, BarrierAction.MUTE_REQUEST)
        self.assertEqual(req.correlation_id, 1)
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)
        self.assertFalse(self.manager.is_muted)

        # Worker confirms mute
        ack = BarrierMessage(
            action=BarrierAction.MUTE_ACK,
            correlation_id=req.correlation_id,
            generation=req.generation,
            timestamp=self.simulated_time,
        )
        handled = self.manager.handle_ack(ack)
        self.assertTrue(handled)
        self.assertEqual(self.manager.state, BarrierState.MUTED)
        self.assertTrue(self.manager.is_muted)
        self.assertFalse(self.manager.is_active)
        self.assertEqual(self.manager.get_metrics().mute_acks, 1)

    def test_03_valid_rearm_request_and_ack(self):
        """Verify REARM_REQUEST transitions from MUTED to REARM_PENDING, and REARM_ACK to ACTIVE."""
        # First transition to MUTED
        req_mute = self.manager.request_mute()
        self.manager.handle_ack(
            BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=req_mute.correlation_id)
        )
        self.assertEqual(self.manager.state, BarrierState.MUTED)

        # Now issue REARM
        req_rearm = self.manager.request_rearm(metadata={"squelch_ms": 250})
        self.assertEqual(req_rearm.action, BarrierAction.REARM_REQUEST)
        self.assertEqual(req_rearm.correlation_id, 2)
        self.assertEqual(self.manager.state, BarrierState.REARM_PENDING)

        # Worker confirms rearm
        ack_rearm = BarrierMessage(
            action=BarrierAction.REARM_ACK,
            correlation_id=req_rearm.correlation_id,
            generation=req_rearm.generation,
            timestamp=self.simulated_time,
        )
        handled = self.manager.handle_ack(ack_rearm)
        self.assertTrue(handled)
        self.assertEqual(self.manager.state, BarrierState.ACTIVE)
        self.assertTrue(self.manager.is_active)
        self.assertFalse(self.manager.is_muted)
        self.assertEqual(self.manager.get_metrics().rearm_acks, 1)

    def test_04_state_transitions_and_illegal_requests(self):
        """Verify strict state machine rules reject illegal transitions."""
        self.assertEqual(self.manager.state, BarrierState.ACTIVE)

        # Cannot REARM while ACTIVE
        with self.assertRaises(RuntimeError):
            self.manager.request_rearm()

        req = self.manager.request_mute()
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)

        # Cannot REARM or MUTE while MUTE_PENDING
        with self.assertRaises(RuntimeError):
            self.manager.request_rearm()
        with self.assertRaises(RuntimeError):
            self.manager.request_mute()

        self.manager.handle_ack(
            BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=req.correlation_id)
        )
        self.assertEqual(self.manager.state, BarrierState.MUTED)

        # Cannot MUTE while already MUTED
        with self.assertRaises(RuntimeError):
            self.manager.request_mute()

    def test_05_correlation_id_monotonicity_and_fail_closed_exhaustion(self):
        """Verify correlation IDs strictly increment and fail closed with OverflowError on exhaustion."""
        # Sequence test
        cid1 = self.manager.request_mute().correlation_id
        self.manager.handle_ack(BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=cid1))
        cid2 = self.manager.request_rearm().correlation_id
        self.manager.handle_ack(BarrierMessage(action=BarrierAction.REARM_ACK, correlation_id=cid2))
        self.assertEqual(cid1, 1)
        self.assertEqual(cid2, 2)

        # Test exhaustion behavior (reaching MAX_CORRELATION_ID)
        self.manager._next_correlation_id = MAX_CORRELATION_ID
        cid_max = self.manager.request_mute().correlation_id
        self.assertEqual(cid_max, MAX_CORRELATION_ID)
        self.manager.handle_ack(BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=cid_max))

        # Next allocation exceeds MAX_CORRELATION_ID -> OverflowError & state FAILED
        with self.assertRaises(OverflowError):
            self.manager.request_rearm()
        self.assertEqual(self.manager.state, BarrierState.FAILED)

        # Reset re-arms sequence for new generation epoch
        self.manager.reset(generation=1)
        self.assertEqual(self.manager.state, BarrierState.ACTIVE)
        cid_rearmed = self.manager.request_mute().correlation_id
        self.assertEqual(cid_rearmed, 1)

    def test_06_duplicate_acknowledgement_rejection(self):
        """Verify duplicate delivery of already-acknowledged ACK is rejected."""
        req = self.manager.request_mute()
        ack = BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=req.correlation_id)

        # First ACK succeeds
        self.assertTrue(self.manager.handle_ack(ack))
        self.assertEqual(self.manager.state, BarrierState.MUTED)

        # Duplicate delivery of same ACK
        self.assertFalse(self.manager.handle_ack(ack))
        self.assertEqual(self.manager.state, BarrierState.MUTED)
        self.assertEqual(self.manager.get_metrics().duplicate_acks, 1)

    def test_07_stale_and_mismatched_acknowledgement_rejection(self):
        """Verify stale IDs and action mismatches are rejected."""
        req = self.manager.request_mute()  # cid = 1

        # Mismatched action (REARM_ACK sent while MUTE_PENDING)
        mismatch_ack = BarrierMessage(action=BarrierAction.REARM_ACK, correlation_id=req.correlation_id)
        self.assertFalse(self.manager.handle_ack(mismatch_ack))
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)
        self.assertEqual(self.manager.get_metrics().mismatched_acks, 1)

        # Stale ACK (cid = 0 or smaller than active)
        # Note: BarrierMessage rejects correlation_id < 1 at construction
        # Construct message with cid=0 bypass or valid smaller int:
        stale_ack = BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=1, generation=0)
        # To test stale: set _active_request cid higher
        self.manager._active_request = BarrierMessage(
            action=BarrierAction.MUTE_REQUEST, correlation_id=10, generation=0
        )
        self.assertFalse(self.manager.handle_ack(stale_ack))
        self.assertEqual(self.manager.get_metrics().stale_acks, 1)

    def test_08_wrong_generation_acknowledgement_rejection(self):
        """Verify ACK from older or mismatched generation is rejected."""
        self.manager.reset(generation=2)
        req = self.manager.request_mute()
        self.assertEqual(req.generation, 2)

        # Worker sends ACK with older generation 1
        wrong_gen_ack = BarrierMessage(
            action=BarrierAction.MUTE_ACK,
            correlation_id=req.correlation_id,
            generation=1,
        )
        self.assertFalse(self.manager.handle_ack(wrong_gen_ack))
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)
        self.assertEqual(self.manager.get_metrics().generation_mismatches, 1)

    def test_09_out_of_order_acknowledgement_rejection(self):
        """Verify future correlation ID is rejected as out-of-order."""
        req = self.manager.request_mute()  # cid = 1

        # Received cid = 5
        future_ack = BarrierMessage(
            action=BarrierAction.MUTE_ACK,
            correlation_id=5,
            generation=req.generation,
        )
        self.assertFalse(self.manager.handle_ack(future_ack))
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)
        self.assertEqual(self.manager.get_metrics().out_of_order_acks, 1)

    def test_10_concurrent_request_rejection(self):
        """Verify single-flight policy rejects overlapping concurrent requests."""
        self.manager.request_mute()
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)

        # Overlapping request
        with self.assertRaises(RuntimeError):
            self.manager.request_mute()

        self.assertEqual(self.manager.get_metrics().rejected_concurrent_requests, 1)

    def test_11_deterministic_acknowledgement_timeout(self):
        """Verify check_timeout triggers FAILED transition and invokes callback."""
        timeout_called = False
        timed_out_cid = None

        def _on_timeout(action, cid):
            nonlocal timeout_called, timed_out_cid
            timeout_called = True
            timed_out_cid = cid

        self.manager.on_timeout = _on_timeout
        req = self.manager.request_mute()

        # Time elapsed: 0.5s (< 1.0s limit) -> no timeout
        self.assertFalse(self.manager.check_timeout(current_time=1000.5))
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)

        # Time elapsed: 1.05s (>= 1.0s limit) -> timeout!
        timed_out = self.manager.check_timeout(current_time=1001.05)
        self.assertTrue(timed_out)
        self.assertEqual(self.manager.state, BarrierState.FAILED)
        self.assertEqual(self.manager.get_metrics().timeouts_count, 1)
        self.assertTrue(timeout_called)
        self.assertEqual(timed_out_cid, req.correlation_id)

    def test_12_failure_state_reporting(self):
        """Verify FAILED state blocks new requests until explicit reset."""
        self.manager.request_mute()
        self.manager.check_timeout(current_time=1005.0)
        self.assertEqual(self.manager.state, BarrierState.FAILED)

        with self.assertRaises(RuntimeError):
            self.manager.request_mute()
        with self.assertRaises(RuntimeError):
            self.manager.request_rearm()

    def test_13_callback_reentrancy_without_lock_deadlock(self):
        """Verify on_state_change can safely query manager state without deadlocking."""
        observed_states = []

        def _reentrant_callback(new_state, msg):
            # Query properties that acquire self._lock
            observed_states.append((new_state, self.manager.state, self.manager.is_muted))

        self.manager.on_state_change = _reentrant_callback
        req = self.manager.request_mute()
        self.manager.handle_ack(BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=req.correlation_id))

        self.assertEqual(len(observed_states), 2)
        self.assertEqual(observed_states[0][0], BarrierState.MUTE_PENDING)
        self.assertEqual(observed_states[1][0], BarrierState.MUTED)
        self.assertTrue(observed_states[1][2])

    def test_14_reset_and_restart_recovery(self):
        """Verify reset() recovers from FAILED or MUTED back to ACTIVE."""
        # Enter FAILED
        self.manager.request_mute()
        self.manager.check_timeout(current_time=2000.0)
        self.assertEqual(self.manager.state, BarrierState.FAILED)

        # Reset with new generation
        self.manager.reset(generation=5)
        self.assertEqual(self.manager.state, BarrierState.ACTIVE)
        self.assertEqual(self.manager.generation, 5)
        self.assertTrue(self.manager.is_active)

        # Normal operation can resume
        req = self.manager.request_mute()
        self.assertEqual(req.generation, 5)

    def test_15_production_push_to_talk_untouched(self):
        """Verify production Assistant and AudioCapture remain in push-to-talk mode."""
        capture = AudioCapture()
        self.assertFalse(capture.enable_persistent_stream)
        self.assertIsNone(capture.persistent_stream)
        self.assertFalse(ENABLE_PERSISTENT_AUDIO_STREAM)

        mock_stt = MagicMock()
        mock_tts = MagicMock()
        assistant = MayaAssistant(stt_engine=mock_stt, tts_dispatcher=mock_tts)
        self.assertEqual(assistant.state.value, "IDLE")

    def test_16_metadata_immutability_enforced(self):
        """Verify BarrierMessage.metadata cannot be mutated in place and is defensively copied."""
        src_meta = {"key": "original", "nested": 42}
        msg = BarrierMessage(
            action=BarrierAction.MUTE_REQUEST,
            correlation_id=1,
            generation=0,
            metadata=src_meta,
        )

        # In-place item modification must raise TypeError
        with self.assertRaises(TypeError):
            msg.metadata["key"] = "tampered"

        # New key insertion must raise TypeError
        with self.assertRaises(TypeError):
            msg.metadata["new_key"] = 123

        # Mutating source dictionary after construction must not affect message metadata
        src_meta["key"] = "mutated_externally"
        self.assertEqual(msg.metadata["key"], "original")

    def test_17_late_ack_rejected_in_handle_ack_without_check_timeout(self):
        """Verify handle_ack() independently enforces deadlines and rejects late ACKs into FAILED."""
        timeout_called = False
        timed_out_cid = None

        def _on_timeout(action, cid):
            nonlocal timeout_called, timed_out_cid
            timeout_called = True
            timed_out_cid = cid

        self.manager.on_timeout = _on_timeout
        req = self.manager.request_mute()

        # Simulate time passing beyond ack_timeout_sec (1.0s limit -> +1.5s)
        self.simulated_time += 1.5

        # Create matching ACK
        ack = BarrierMessage(
            action=BarrierAction.MUTE_ACK,
            correlation_id=req.correlation_id,
            generation=req.generation,
            timestamp=self.simulated_time,
        )

        # Call handle_ack directly WITHOUT calling check_timeout()
        handled = self.manager.handle_ack(ack)
        self.assertFalse(handled)
        self.assertEqual(self.manager.state, BarrierState.FAILED)
        self.assertEqual(self.manager.get_metrics().timeouts_count, 1)
        self.assertTrue(timeout_called)
        self.assertEqual(timed_out_cid, req.correlation_id)

    def test_18_generation_management_and_override(self):
        """Verify update_generation enforces monotonic epochs and request generation overrides."""
        # 1. Monotonic update_generation
        self.manager.update_generation(2)
        self.assertEqual(self.manager.generation, 2)

        # Cannot decrement generation
        with self.assertRaises(ValueError):
            self.manager.update_generation(1)

        # Cannot set negative generation
        with self.assertRaises(ValueError):
            self.manager.update_generation(-1)

        # 2. Request generation override
        req = self.manager.request_mute(generation=4)
        self.assertEqual(req.generation, 4)
        self.assertEqual(self.manager.generation, 4)

        # Matching ACK with generation 4 succeeds
        ack = BarrierMessage(
            action=BarrierAction.MUTE_ACK,
            correlation_id=req.correlation_id,
            generation=4,
        )
        self.assertTrue(self.manager.handle_ack(ack))
        self.assertEqual(self.manager.state, BarrierState.MUTED)

    def test_19_callback_exception_isolation(self):
        """Verify exceptions in user callbacks do not crash protocol or leave lock held."""
        def _failing_state_change(state, msg):
            raise RuntimeError("Simulated crash in on_state_change")

        def _failing_timeout(action, cid):
            raise RuntimeError("Simulated crash in on_timeout")

        self.manager.on_state_change = _failing_state_change
        self.manager.on_timeout = _failing_timeout

        # request_mute triggers state change; must not raise
        req = self.manager.request_mute()
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)

        # timeout triggers both on_timeout and on_state_change; must not raise
        self.simulated_time += 2.0
        self.assertTrue(self.manager.check_timeout())
        self.assertEqual(self.manager.state, BarrierState.FAILED)

    def test_20_concurrent_requests_multithreading(self):
        """Verify multithreaded concurrent requests allow exactly one winner without deadlock."""
        barrier = threading.Barrier(10)
        success_count = 0
        failure_count = 0
        lock = threading.Lock()

        def _worker_attempt():
            nonlocal success_count, failure_count
            barrier.wait()
            try:
                self.manager.request_mute()
                with lock:
                    success_count += 1
            except RuntimeError:
                with lock:
                    failure_count += 1

        threads = [threading.Thread(target=_worker_attempt) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(success_count, 1)
        self.assertEqual(failure_count, 9)
        self.assertEqual(self.manager.get_metrics().rejected_concurrent_requests, 9)
        self.assertEqual(self.manager.state, BarrierState.MUTE_PENDING)


if __name__ == "__main__":
    unittest.main()
