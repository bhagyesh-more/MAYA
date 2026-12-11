"""Deterministic synthetic tests for MAYA Orchestration State Machine Foundation (Milestone 8A).

Tests all state validation rules, readiness predicates, token invalidation, acknowledgement
guards, lock topology, and concurrency isolation without opening physical hardware or making
network requests.
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Optional

from src.audio.orchestrator import (
    OrchestratorEvent,
    OrchestratorState,
    OrchestratorStateMachine,
    ReadinessEvaluation,
    RecoveryEvidence,
    SessionToken,
    TransitionResult,
    evaluate_listening_readiness,
)


class FakeAudioStream:
    """Synthetic audio stream implementing PersistentAudioStream interface."""

    def __init__(self, is_running: bool = True, active_generation: int = 0):
        self.is_running = is_running
        self.active_generation = active_generation


class FakeWakeDetector:
    """Synthetic wake detector implementing WakeDetector interface."""

    def __init__(self, is_initialized: bool = True):
        self.is_initialized = is_initialized


class FakeAudioRingBuffer:
    """Synthetic ring buffer implementing AudioRingBuffer interface."""

    def __init__(
        self,
        available_samples: int = 32000,
        has_discontinuity: bool = False,
    ):
        self.available_samples = available_samples
        self.has_discontinuity = has_discontinuity


class FakeBarrierCoordinator:
    """Synthetic barrier manager coordinator implementing BarrierManager interface."""

    def __init__(
        self,
        is_active: bool = True,
        active_generation: int = 0,
        state: str = "ACTIVE",
    ):
        self.is_active = is_active
        self.active_generation = active_generation
        self.state = state


class FakeAudioWakeWorker:
    """Synthetic audio wake worker implementing AudioWakeWorker interface."""

    def __init__(
        self,
        is_running: bool = True,
        is_suppressed: bool = False,
        is_squelching: bool = False,
        squelch_remaining_samples: int = 0,
        is_pre_roll_valid: bool = True,
        pre_roll_samples: int = 32000,
        active_generation: int = 0,
        run_id: int = 1,
        detector: Optional[FakeWakeDetector] = None,
        ring_buffer: Optional[FakeAudioRingBuffer] = None,
    ):
        self.is_running = is_running
        self.is_suppressed = is_suppressed
        self.is_squelching = is_squelching
        self.squelch_remaining_samples = squelch_remaining_samples
        self.is_pre_roll_valid = is_pre_roll_valid
        self.pre_roll_samples = pre_roll_samples
        self.active_generation = active_generation
        self.run_id = run_id
        self.detector = detector or FakeWakeDetector()
        self.ring_buffer = ring_buffer or FakeAudioRingBuffer()


class TestOrchestratorStateValidation(unittest.TestCase):
    """Verifies state machine initialization, legal transitions, and illegal rejections."""

    def setUp(self):
        self.stream = FakeAudioStream(is_running=True, active_generation=1)
        self.ring_buffer = FakeAudioRingBuffer(available_samples=32000, has_discontinuity=False)
        self.detector = FakeWakeDetector(is_initialized=True)
        self.barrier = FakeBarrierCoordinator(is_active=True, active_generation=1)
        self.worker = FakeAudioWakeWorker(
            is_running=True,
            is_suppressed=False,
            is_squelching=False,
            squelch_remaining_samples=0,
            is_pre_roll_valid=True,
            active_generation=1,
            run_id=1,
            detector=self.detector,
            ring_buffer=self.ring_buffer,
        )
        self.sm = OrchestratorStateMachine(
            worker=self.worker,
            stream=self.stream,
            barrier_coordinator=self.barrier,
            ring_buffer=self.ring_buffer,
            detector=self.detector,
            initial_generation=1,
        )

    def test_initial_state_is_stopped(self):
        self.assertEqual(self.sm.state, OrchestratorState.STOPPED)
        self.assertIsNone(self.sm.active_session_token)

    def test_complete_legal_happy_path(self):
        """Tests the full end-to-end lifecycle transition chain."""
        # 1. STOPPED -> STARTING
        res = self.sm.transition(OrchestratorEvent.START)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.STARTING)

        # 2. STARTING -> REARM_SQUELCHING
        res = self.sm.transition(OrchestratorEvent.COMPONENTS_INITIALIZED)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.REARM_SQUELCHING)

        # 3. REARM_SQUELCHING -> LISTENING_FOR_WAKE
        res = self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.LISTENING_FOR_WAKE)

        # 4. LISTENING_FOR_WAKE -> CAPTURING_COMMAND
        res = self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.CAPTURING_COMMAND)
        token = self.sm.active_session_token
        self.assertIsNotNone(token)
        self.assertEqual(token.stream_generation, 1)

        # 5. CAPTURING_COMMAND -> TRANSCRIBING
        res = self.sm.transition(OrchestratorEvent.COMMAND_CAPTURED, session_token=token)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.TRANSCRIBING)

        # 6. TRANSCRIBING -> PROCESSING_REQUEST
        res = self.sm.transition(OrchestratorEvent.TRANSCRIPTION_ACCEPTED, session_token=token)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.PROCESSING_REQUEST)

        # 7. PROCESSING_REQUEST -> MUTING
        res = self.sm.transition(
            OrchestratorEvent.RESPONSE_REQUIRES_SPEECH,
            session_token=token,
            correlation_id=101,
        )
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.MUTING)
        self.assertEqual(self.sm.active_barrier_correlation_id, 101)

        # 8. MUTING -> MUTED
        res = self.sm.transition(
            OrchestratorEvent.MUTE_ACKNOWLEDGED,
            correlation_id=101,
            generation=1,
        )
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.MUTED)
        self.assertIsNone(self.sm.active_barrier_correlation_id)

        # 9. MUTED -> SPEAKING
        res = self.sm.transition(OrchestratorEvent.PLAYBACK_STARTED, session_token=token)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.SPEAKING)

        # 10. SPEAKING -> REARMING
        res = self.sm.transition(
            OrchestratorEvent.PLAYBACK_FINISHED,
            session_token=token,
            correlation_id=102,
        )
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.REARMING)
        self.assertEqual(self.sm.active_barrier_correlation_id, 102)

        # 11. REARMING -> REARM_SQUELCHING (Crucial: Not directly to LISTENING_FOR_WAKE!)
        res = self.sm.transition(
            OrchestratorEvent.REARM_ACKNOWLEDGED,
            correlation_id=102,
            generation=1,
        )
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.REARM_SQUELCHING)

        # 12. REARM_SQUELCHING -> LISTENING_FOR_WAKE
        res = self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.LISTENING_FOR_WAKE)

    def test_illegal_transition_rejected_and_state_preserved(self):
        # Attempt illegal jump STOPPED -> SPEAKING
        res = self.sm.transition(OrchestratorEvent.PLAYBACK_STARTED)
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.STOPPED)
        self.assertIn("not allowed in state 'STOPPED'", res.reason)

        # Advance to STARTING
        self.sm.transition(OrchestratorEvent.START)
        self.assertEqual(self.sm.state, OrchestratorState.STARTING)

        # Attempt illegal jump STARTING -> LISTENING_FOR_WAKE directly
        res = self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.STARTING)

    def test_failed_state_cannot_silently_return_to_listening(self):
        self.sm.transition(OrchestratorEvent.START)
        self.sm.transition(OrchestratorEvent.FATAL_ERROR)
        self.assertEqual(self.sm.state, OrchestratorState.FAILED)

        # Attempt to resume listening
        res = self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.FAILED)

        res = self.sm.transition(OrchestratorEvent.START)
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.FAILED)

    def test_shutdown_invalidates_active_session(self):
        self.sm.transition(OrchestratorEvent.START)
        self.sm.transition(OrchestratorEvent.COMPONENTS_INITIALIZED)
        self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)

        token = self.sm.active_session_token
        self.assertIsNotNone(token)
        self.assertTrue(self.sm.is_current_session(token))

        # Execute shutdown
        res = self.sm.transition(OrchestratorEvent.STOP)
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.STOPPED)
        self.assertIsNone(self.sm.active_session_token)
        self.assertFalse(self.sm.is_current_session(token))


class TestOrchestratorReadinessEvaluator(unittest.TestCase):
    """Verifies fail-closed readiness evaluation under all edge cases."""

    def setUp(self):
        self.stream = FakeAudioStream(is_running=True, active_generation=2)
        self.ring_buffer = FakeAudioRingBuffer(available_samples=32000, has_discontinuity=False)
        self.detector = FakeWakeDetector(is_initialized=True)
        self.barrier = FakeBarrierCoordinator(is_active=True, active_generation=2)
        self.worker = FakeAudioWakeWorker(
            is_running=True,
            is_suppressed=False,
            is_squelching=False,
            squelch_remaining_samples=0,
            is_pre_roll_valid=True,
            pre_roll_samples=32000,
            active_generation=2,
            run_id=1,
            detector=self.detector,
            ring_buffer=self.ring_buffer,
        )

    def test_readiness_succeeds_when_all_conditions_satisfied(self):
        eval_res = evaluate_listening_readiness(
            worker=self.worker,
            stream=self.stream,
            barrier_coordinator=self.barrier,
            ring_buffer=self.ring_buffer,
            detector=self.detector,
        )
        self.assertTrue(eval_res.ready)
        self.assertIn("confirmed", eval_res.reason)

    def test_readiness_fails_when_worker_stopped(self):
        self.worker.is_running = False
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Worker thread is not running", eval_res.reason)

    def test_readiness_fails_when_stream_stopped(self):
        self.stream.is_running = False
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Audio stream is not running", eval_res.reason)

    def test_readiness_fails_while_suppressed_or_muted(self):
        self.worker.is_suppressed = True
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Worker is suppressed", eval_res.reason)

    def test_readiness_fails_while_squelch_remains(self):
        self.worker.is_squelching = True
        self.worker.squelch_remaining_samples = 1600
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Worker is squelching", eval_res.reason)

        # Squelching flag false but samples > 0
        self.worker.is_squelching = False
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("remaining samples != 0", eval_res.reason)

    def test_readiness_fails_when_pre_roll_invalid_or_insufficient(self):
        self.worker.is_pre_roll_valid = False
        eval_res = evaluate_listening_readiness(
            self.worker, self.stream, self.barrier, ring_buffer=self.ring_buffer
        )
        self.assertFalse(eval_res.ready)
        self.assertIn("pre-roll buffer is not valid", eval_res.reason)

        # Pre-roll valid flag True, but available samples insufficient
        self.worker.is_pre_roll_valid = True
        self.ring_buffer.available_samples = 16000
        self.worker.pre_roll_samples = 32000
        eval_res = evaluate_listening_readiness(
            self.worker, self.stream, self.barrier, ring_buffer=self.ring_buffer
        )
        self.assertFalse(eval_res.ready)
        self.assertIn("Insufficient pre-roll samples", eval_res.reason)

    def test_readiness_fails_after_discontinuity(self):
        self.ring_buffer.has_discontinuity = True
        eval_res = evaluate_listening_readiness(
            self.worker, self.stream, self.barrier, ring_buffer=self.ring_buffer
        )
        self.assertFalse(eval_res.ready)
        self.assertIn("reports discontinuity", eval_res.reason)

    def test_readiness_fails_on_generation_mismatch(self):
        # Worker lags behind stream
        self.worker.active_generation = 1
        self.stream.active_generation = 2
        self.barrier.active_generation = 2
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Generation mismatch", eval_res.reason)

        # Barrier lags behind
        self.worker.active_generation = 2
        self.barrier.active_generation = 1
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Generation mismatch", eval_res.reason)

    def test_readiness_fails_when_coordinator_not_active(self):
        self.barrier.is_active = False
        self.barrier.state = "MUTED"
        eval_res = evaluate_listening_readiness(self.worker, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Barrier coordinator is not active", eval_res.reason)

    def test_readiness_fails_closed_on_missing_property_or_exception(self):
        class ExplodingWorker:
            @property
            def is_running(self):
                raise RuntimeError("Explosion in worker diagnostics")

        eval_res = evaluate_listening_readiness(ExplodingWorker(), self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("exception", eval_res.reason)

        # None dependencies fail closed
        eval_res = evaluate_listening_readiness(None, self.stream, self.barrier)
        self.assertFalse(eval_res.ready)
        self.assertIn("Worker dependency is None", eval_res.reason)


class TestOrchestratorAcknowledgements(unittest.TestCase):
    """Verifies correlation, epoch generation, and squelch boundaries for mute/rearm ACKs."""

    def setUp(self):
        self.stream = FakeAudioStream(is_running=True, active_generation=3)
        self.ring_buffer = FakeAudioRingBuffer(available_samples=32000, has_discontinuity=False)
        self.barrier = FakeBarrierCoordinator(is_active=True, active_generation=3)
        self.worker = FakeAudioWakeWorker(
            is_running=True,
            is_suppressed=False,
            is_squelching=False,
            squelch_remaining_samples=0,
            is_pre_roll_valid=True,
            active_generation=3,
            run_id=2,
            ring_buffer=self.ring_buffer,
        )
        self.sm = OrchestratorStateMachine(
            worker=self.worker,
            stream=self.stream,
            barrier_coordinator=self.barrier,
            ring_buffer=self.ring_buffer,
            initial_generation=3,
        )
        # Advance to SPEAKING state
        self.sm.transition(OrchestratorEvent.START)
        self.sm.transition(OrchestratorEvent.COMPONENTS_INITIALIZED)
        self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=3)
        self.token = self.sm.active_session_token
        self.sm.transition(OrchestratorEvent.COMMAND_CAPTURED, session_token=self.token)
        self.sm.transition(OrchestratorEvent.TRANSCRIPTION_ACCEPTED, session_token=self.token)
        self.sm.transition(
            OrchestratorEvent.RESPONSE_REQUIRES_SPEECH,
            session_token=self.token,
            correlation_id=50,
        )
        self.sm.transition(
            OrchestratorEvent.MUTE_ACKNOWLEDGED,
            correlation_id=50,
            generation=3,
        )
        self.sm.transition(OrchestratorEvent.PLAYBACK_STARTED, session_token=self.token)
        self.assertEqual(self.sm.state, OrchestratorState.SPEAKING)

    def test_rearm_ack_transitions_to_rearm_squelching_not_listening(self):
        # Playback completes; orchestrator requests rearm with cid=51
        self.sm.transition(
            OrchestratorEvent.PLAYBACK_FINISHED,
            session_token=self.token,
            correlation_id=51,
        )
        self.assertEqual(self.sm.state, OrchestratorState.REARMING)

        # Worker emits REARM_ACK
        res = self.sm.transition(
            OrchestratorEvent.REARM_ACKNOWLEDGED,
            correlation_id=51,
            generation=3,
        )
        self.assertTrue(res.success)
        # MUST transition to REARM_SQUELCHING, NEVER directly to LISTENING_FOR_WAKE
        self.assertEqual(self.sm.state, OrchestratorState.REARM_SQUELCHING)
        self.assertNotEqual(self.sm.state, OrchestratorState.LISTENING_FOR_WAKE)

    def test_rearm_ack_rejects_wrong_correlation_id(self):
        self.sm.transition(
            OrchestratorEvent.PLAYBACK_FINISHED,
            session_token=self.token,
            correlation_id=51,
        )
        res = self.sm.transition(
            OrchestratorEvent.REARM_ACKNOWLEDGED,
            correlation_id=999,  # Mismatched correlation ID
            generation=3,
        )
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.REARMING)
        self.assertIn("correlation_id mismatch", res.reason)

    def test_rearm_ack_rejects_wrong_generation(self):
        self.sm.transition(
            OrchestratorEvent.PLAYBACK_FINISHED,
            session_token=self.token,
            correlation_id=51,
        )
        res = self.sm.transition(
            OrchestratorEvent.REARM_ACKNOWLEDGED,
            correlation_id=51,
            generation=2,  # Stale generation
        )
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.REARMING)
        self.assertIn("generation mismatch", res.reason)

    def test_readiness_reached_after_squelch_and_clean_preroll(self):
        self.sm.transition(
            OrchestratorEvent.PLAYBACK_FINISHED,
            session_token=self.token,
            correlation_id=51,
        )
        self.sm.transition(
            OrchestratorEvent.REARM_ACKNOWLEDGED,
            correlation_id=51,
            generation=3,
        )
        self.assertEqual(self.sm.state, OrchestratorState.REARM_SQUELCHING)

        # Worker is currently squelching -> readiness check must fail
        self.worker.is_squelching = True
        self.worker.squelch_remaining_samples = 800
        self.worker.is_pre_roll_valid = False

        res = self.sm.check_and_transition_readiness()
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.REARM_SQUELCHING)

        # Squelch finishes, clean pre-roll valid -> readiness succeeds
        self.worker.is_squelching = False
        self.worker.squelch_remaining_samples = 0
        self.worker.is_pre_roll_valid = True

        res = self.sm.check_and_transition_readiness()
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.LISTENING_FOR_WAKE)


class TestOrchestratorSessionIdentity(unittest.TestCase):
    """Verifies SessionToken generation, staleness rejection, and run-identity tracking."""

    def setUp(self):
        self.stream = FakeAudioStream(is_running=True, active_generation=1)
        self.worker = FakeAudioWakeWorker(
            is_running=True,
            active_generation=1,
            run_id=10,
        )
        self.barrier = FakeBarrierCoordinator(is_active=True, active_generation=1)
        self.sm = OrchestratorStateMachine(
            worker=self.worker,
            stream=self.stream,
            barrier_coordinator=self.barrier,
            initial_generation=1,
        )
        self.sm.transition(OrchestratorEvent.START)
        self.sm.transition(OrchestratorEvent.COMPONENTS_INITIALIZED)
        self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)

    def test_current_token_accepted_and_valid(self):
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)
        token = self.sm.active_session_token
        self.assertIsNotNone(token)
        self.assertTrue(self.sm.is_current_session(token))

    def test_cancelled_token_rejected(self):
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)
        token = self.sm.active_session_token

        self.sm.invalidate_active_session("User canceled")
        self.assertFalse(self.sm.is_current_session(token))

    def test_older_session_token_rejected_after_new_session(self):
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)
        token1 = self.sm.active_session_token

        # Session 1 times out
        self.sm.transition(OrchestratorEvent.COMMAND_TIMEOUT, session_token=token1)
        self.assertEqual(self.sm.state, OrchestratorState.LISTENING_FOR_WAKE)

        # Session 2 begins
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)
        token2 = self.sm.active_session_token
        self.assertNotEqual(token1.session_id, token2.session_id)

        # Delayed task from Session 1 attempts to commit
        res = self.sm.transition(OrchestratorEvent.COMMAND_CAPTURED, session_token=token1)
        self.assertFalse(res.success)
        self.assertIn("Stale or invalid SessionToken", res.reason)
        self.assertEqual(self.sm.state, OrchestratorState.CAPTURING_COMMAND)

    def test_older_generation_token_rejected(self):
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)
        token = self.sm.active_session_token

        # Stream generation advances due to recovery
        self.stream.active_generation = 2
        self.assertFalse(self.sm.is_current_session(token))

    def test_older_worker_run_token_rejected(self):
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)
        token = self.sm.active_session_token

        # Worker restarts and increments run_id
        self.worker.run_id = 11
        self.assertFalse(self.sm.is_current_session(token))


class TestOrchestratorConcurrencyAndLockTopology(unittest.TestCase):
    """Verifies non-blocking lock topology and thread safety."""

    def setUp(self):
        self.stream = FakeAudioStream(is_running=True, active_generation=1)
        self.worker = FakeAudioWakeWorker(
            is_running=True,
            active_generation=1,
            run_id=1,
        )
        self.barrier = FakeBarrierCoordinator(is_active=True, active_generation=1)
        self.sm = OrchestratorStateMachine(
            worker=self.worker,
            stream=self.stream,
            barrier_coordinator=self.barrier,
            initial_generation=1,
        )

    def test_listeners_executed_outside_state_lock(self):
        """Verifies that listener callbacks do not hold self._lock (preventing deadlocks)."""
        lock_held_in_callback = None

        def listener(from_st, to_st, event):
            nonlocal lock_held_in_callback
            # Attempt to acquire lock without blocking; if held, acquire fails
            # Because RLock allows reentrant acquire by same thread, we test via another thread:
            def probe():
                nonlocal lock_held_in_callback
                acquired = self.sm._lock.acquire(blocking=False)
                if acquired:
                    self.sm._lock.release()
                    lock_held_in_callback = False
                else:
                    lock_held_in_callback = True

            t = threading.Thread(target=probe)
            t.start()
            t.join()

        self.sm.add_listener(listener)
        self.sm.transition(OrchestratorEvent.START)

        self.assertIsNotNone(lock_held_in_callback)
        self.assertFalse(lock_held_in_callback, "Orchestrator lock was held during listener callback!")

    def test_concurrent_transitions_thread_safe(self):
        """Exercises concurrent transition attempts without state corruption."""
        self.sm.transition(OrchestratorEvent.START)
        self.sm.transition(OrchestratorEvent.COMPONENTS_INITIALIZED)
        self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)

        results = []

        def worker_task(event):
            res = self.sm.transition(event)
            results.append(res)

        threads = [
            threading.Thread(target=worker_task, args=(OrchestratorEvent.WAKE_DETECTED,)),
            threading.Thread(target=worker_task, args=(OrchestratorEvent.STOP,)),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Final state must be one of the legal destinations
        self.assertIn(self.sm.state, [OrchestratorState.CAPTURING_COMMAND, OrchestratorState.STOPPED])


class TestOrchestratorRecoveryFlow(unittest.TestCase):
    """Verifies atomic recovery state transitions and evidence guards."""

    def setUp(self):
        self.stream = FakeAudioStream(is_running=True, active_generation=1)
        self.worker = FakeAudioWakeWorker(is_running=True, active_generation=1)
        self.barrier = FakeBarrierCoordinator(is_active=True, active_generation=1)
        self.sm = OrchestratorStateMachine(
            worker=self.worker,
            stream=self.stream,
            barrier_coordinator=self.barrier,
            initial_generation=1,
        )
        self.sm.transition(OrchestratorEvent.START)
        self.sm.transition(OrchestratorEvent.COMPONENTS_INITIALIZED)
        self.sm.transition(OrchestratorEvent.READINESS_CONFIRMED)
        self.sm.transition(OrchestratorEvent.WAKE_DETECTED, generation=1)

    def test_recovery_initiated_from_operational_state(self):
        res = self.sm.transition(
            OrchestratorEvent.RECOVERY_INITIATED,
            reason="Simulated worker crash",
        )
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.RECOVERING)
        self.assertIsNone(self.sm.active_session_token)

    def test_recovery_completed_requires_valid_evidence(self):
        self.sm.transition(OrchestratorEvent.RECOVERY_INITIATED)
        self.assertEqual(self.sm.state, OrchestratorState.RECOVERING)

        # Missing evidence rejected
        res = self.sm.transition(OrchestratorEvent.RECOVERY_COMPLETED)
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.RECOVERING)

        # Flawed evidence rejected (worker not running)
        flawed_evidence = RecoveryEvidence(
            recovered_generation=2,
            worker_running=False,
            stream_running=True,
            coordinator_active=True,
        )
        res = self.sm.transition(
            OrchestratorEvent.RECOVERY_COMPLETED,
            recovery_evidence=flawed_evidence,
        )
        self.assertFalse(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.RECOVERING)

        # Valid evidence accepted -> transitions to REARM_SQUELCHING
        valid_evidence = RecoveryEvidence(
            recovered_generation=2,
            worker_running=True,
            stream_running=True,
            coordinator_active=True,
        )
        res = self.sm.transition(
            OrchestratorEvent.RECOVERY_COMPLETED,
            recovery_evidence=valid_evidence,
        )
        self.assertTrue(res.success)
        self.assertEqual(self.sm.state, OrchestratorState.REARM_SQUELCHING)
        self.assertEqual(self.sm.active_generation, 2)


if __name__ == "__main__":
    unittest.main()
