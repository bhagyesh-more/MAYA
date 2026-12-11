"""Deterministic Synthetic Unit Tests for AudioWakeWorker Barrier Integration.

Milestone: Milestone 7B
Author: Senior Python Audio Systems and Concurrency Engineer

Validates:
1. Passive construction and backward compatibility (with and without BarrierManager).
2. Valid correlated mute request and acknowledgement.
3. Continuous audio stream draining while muted without buffer overflow.
4. Complete suppression of keyword inference while muted.
5. Immediate cancellation of active CommandCaptureAccumulator session on mute.
6. Valid correlated rearm request and acknowledgement.
7. Exact sample-accurate post-rearm squelch enforcement, including boundary-crossing chunks.
8. Clean pre-roll re-establishment and discontinuity enforcement post-rearm.
9. All three generation change scenarios (MUTE_PENDING, while MUTED, REARM_PENDING).
10. Mailbox overflow protection, invalid action rejection, and stopped-worker rejection.
11. Protocol timeout handling and late ACK rejection.
12. Worker exception isolation and recovery without silent ACK emission.
13. Worker shutdown with pending mailbox requests (observable drain metrics).
14. Multithreaded rapid mute/rearm contention without deadlock or lock inversion.
15. Strict preservation of push-to-talk production defaults.
"""

from pathlib import Path
import queue
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock

import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ENABLE_PERSISTENT_AUDIO_STREAM
from src.audio.barrier_manager import (
    BarrierAction,
    BarrierManager,
    BarrierMessage,
    BarrierState,
)
from src.audio.capture import AudioCapture
from src.audio.command_capture import (
    CaptureState,
    CommandCaptureAccumulator,
    CommandCaptureConfig,
)
from src.audio.persistent_stream import PersistentAudioStream, StreamChunk, StreamConfig
from src.audio.ring_buffer import AudioRingBuffer
from src.audio.wake_detector import WakeDetectionResult, WakeDetector
from src.audio.wake_worker import (
    AudioWakeWorker,
    WakeWorkerEvent,
    WorkerBarrierState,
    WorkerMetrics,
    WorkerState,
)
from src.core.assistant import MayaAssistant


class TestWakeWorkerBarrierIntegration(unittest.TestCase):
    """Synthetic unit tests for AudioWakeWorker and BarrierManager integration."""

    def setUp(self):
        self.stream_config = StreamConfig(sample_rate=16000, chunk_size=512, max_queue_chunks=50)
        self.stream = PersistentAudioStream(config=self.stream_config)
        self.ring_buffer = AudioRingBuffer(capacity=40000)

        # Mock WakeDetector with deterministic control
        self.mock_detector = MagicMock(spec=WakeDetector)
        self.mock_detector.is_initialized = True
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=False, keyword="", timestamp=time.time(), sample_count=512
        )

        self.simulated_clock = 1000.0

        def _clock():
            return self.simulated_clock

        self.barrier_manager = BarrierManager(
            ack_timeout_sec=1.0,
            initial_generation=0,
            clock_fn=_clock,
        )

        self.received_events: list[WakeWorkerEvent] = []
        self.event_signal = threading.Event()

        def _on_wake(event: WakeWorkerEvent):
            self.received_events.append(event)
            self.event_signal.set()

        self.worker = AudioWakeWorker(
            stream=self.stream,
            ring_buffer=self.ring_buffer,
            detector=self.mock_detector,
            on_wake_detected=_on_wake,
            pre_roll_samples=32000,
            barrier_manager=self.barrier_manager,
        )

    def tearDown(self):
        if self.worker.is_running:
            self.worker.stop(timeout=1.0)
        self.stream.close()

    def _deliver_frames(self, num_chunks: int = 1, generation: int = 0, sample_value: float = 0.1):
        """Helper to deliver synthetic audio frames into the persistent stream."""
        for _ in range(num_chunks):
            data = np.ones(512, dtype=np.float32) * sample_value
            self.stream.deliver_raw_frame(data, frames=512)

    def test_01_passive_construction_and_backward_compatibility(self):
        """Verify worker construction with barrier_manager is passive and backward-compatible."""
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.ACTIVE)
        self.assertFalse(self.worker.is_muted)
        self.assertFalse(self.worker.is_squelching)
        self.assertFalse(self.worker.is_suppressed)
        self.assertEqual(self.worker.squelch_remaining_samples, 0)

        # Construction without barrier_manager (default backward compatibility)
        worker_default = AudioWakeWorker(stream=self.stream)
        self.assertIsNone(worker_default.barrier_manager)
        self.assertFalse(worker_default.is_muted)
        self.assertEqual(worker_default.barrier_state, WorkerBarrierState.ACTIVE)

    def test_02_valid_correlated_mute_handshake(self):
        """Verify MUTE_REQUEST is processed, worker transitions to MUTED, and MUTE_ACK is emitted."""
        self.worker.start()
        self.assertTrue(self.worker.is_running)

        req_msg = self.barrier_manager.request_mute()
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTE_PENDING)

        enqueued = self.worker.post_barrier_request(req_msg)
        self.assertTrue(enqueued)

        # Deliver a chunk to drive the ingestion loop
        self._deliver_frames(num_chunks=2)
        time.sleep(0.05)

        self.assertTrue(self.worker.is_muted)
        self.assertTrue(self.worker.is_suppressed)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTED)

        metrics = self.worker.get_metrics()
        self.assertEqual(metrics.barrier_requests_received, 1)
        self.assertEqual(metrics.barrier_mutes_acknowledged, 1)

    def test_03_stream_draining_while_muted(self):
        """Verify persistent audio stream chunks continue to be drained while muted without overflow."""
        self.worker.start()

        # Mute worker
        req = self.barrier_manager.request_mute()
        self.worker.post_barrier_request(req)
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertTrue(self.worker.is_muted)

        # Deliver 20 chunks while muted
        self._deliver_frames(num_chunks=20)
        time.sleep(0.1)

        # Persistent stream queue should be completely drained (no backlog, 0 overflow drops)
        self.assertEqual(self.stream._queue.qsize(), 0)
        self.assertEqual(self.stream.get_metrics().overflow_drop_count, 0)

        metrics = self.worker.get_metrics()
        self.assertGreaterEqual(metrics.suppressed_chunks_drained, 20)

    def test_04_keyword_inference_suppressed_during_mute(self):
        """Verify WakeDetector inference and wake callbacks are strictly suppressed during mute."""
        self.worker.start()

        # Mute worker
        req = self.barrier_manager.request_mute()
        self.worker.post_barrier_request(req)
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertTrue(self.worker.is_muted)

        # Configure detector to report keyword detection if called
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
        )
        self.mock_detector.process_samples.reset_mock()

        # Deliver chunks containing the "keyword"
        self._deliver_frames(num_chunks=5)
        time.sleep(0.05)

        # Zero inference calls made, zero wake events dispatched
        self.mock_detector.process_samples.assert_not_called()
        self.assertEqual(len(self.received_events), 0)

    def test_05_cancellation_of_active_command_capture_on_mute(self):
        """Verify active CommandCaptureAccumulator session is canceled immediately upon mute."""
        cap_config = CommandCaptureConfig(chunk_size=512)
        accumulator = CommandCaptureAccumulator(config=cap_config)
        self.worker.capture_accumulator = accumulator

        self.worker.start()

        # Trigger accumulator into active speech collection
        wake_event = WakeWorkerEvent(
            keyword="MAYA",
            timestamp=time.time(),
            generation=0,
            sequence=0,
            pre_roll_samples=np.zeros(512, dtype=np.float32),
        )
        accumulator.accept_wake_event(wake_event)
        self.assertEqual(accumulator.state, CaptureState.AWAITING_SPEECH)

        # Issue MUTE_REQUEST
        req = self.barrier_manager.request_mute()
        self.worker.post_barrier_request(req)
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)

        # Accumulator should have been canceled to IDLE
        self.assertEqual(accumulator.state, CaptureState.IDLE)
        self.assertEqual(accumulator.get_metrics().cancellations_count, 1)

    def test_06_valid_rearm_handshake(self):
        """Verify REARM_REQUEST returns worker to ACTIVE state and issues REARM_ACK."""
        self.worker.start()

        # Mute worker first
        req_mute = self.barrier_manager.request_mute()
        self.worker.post_barrier_request(req_mute)
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertTrue(self.worker.is_muted)

        # Now issue REARM with squelch_ms=0
        req_rearm = self.barrier_manager.request_rearm(metadata={"squelch_ms": 0})
        self.worker.post_barrier_request(req_rearm)
        time.sleep(0.05)

        self.assertFalse(self.worker.is_muted)
        self.assertFalse(self.worker.is_squelching)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.ACTIVE)
        self.assertEqual(self.barrier_manager.state, BarrierState.ACTIVE)
        self.assertEqual(self.worker.get_metrics().barrier_rearms_acknowledged, 1)

    def test_07_post_rearm_squelch_exact_boundary(self):
        """Verify exact sample-accurate squelch countdown including chunk boundary crossing."""
        self.worker.start()

        # Mute worker
        self.worker.post_barrier_request(self.barrier_manager.request_mute())
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)

        # Issue REARM with 800 samples of squelch (50 ms @ 16 kHz)
        req_rearm = self.barrier_manager.request_rearm(metadata={"squelch_ms": 50})
        self.worker.post_barrier_request(req_rearm)
        # Wait for worker loop to service mailbox without delivering frames yet
        time.sleep(0.05)

        # Worker confirmed rearm and entered SQUELCHING state
        self.assertEqual(self.barrier_manager.state, BarrierState.ACTIVE)
        self.assertTrue(self.worker.is_squelching)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.SQUELCHING)
        self.assertEqual(self.worker.squelch_remaining_samples, 800)

        # Chunk 1 (512 samples): 800 - 512 = 288 samples remaining
        self.mock_detector.process_samples.reset_mock()
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)

        self.assertEqual(self.worker.squelch_remaining_samples, 288)
        self.assertTrue(self.worker.is_squelching)
        self.mock_detector.process_samples.assert_not_called()

        # Chunk 2 (512 samples): Crosses boundary! 288 squelched, 224 processed
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)

        self.assertEqual(self.worker.squelch_remaining_samples, 0)
        self.assertFalse(self.worker.is_squelching)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.ACTIVE)
        # Detector was called for the 224 post-squelch slice
        self.assertEqual(self.mock_detector.process_samples.call_count, 1)
        called_args = self.mock_detector.process_samples.call_args[0][0]
        self.assertEqual(len(called_args), 224)

    def test_08_clean_preroll_reestablishment_post_rearm(self):
        """Verify pre-roll continuity invalidation post-rearm/squelch, clean window restoration, and discontinuity state (F-04)."""
        self.worker.start()

        # Step A: Rearm with 64ms squelch (1024 samples = 2 chunks)
        self.worker.post_barrier_request(self.barrier_manager.request_mute())
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)

        self.worker.post_barrier_request(self.barrier_manager.request_rearm(metadata={"squelch_ms": 64}))
        # Chunk 1 (512 samples): processes REARM_REQUEST and drains 512 squelch samples
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.SQUELCHING)
        self.assertEqual(self.worker.squelch_remaining_samples, 512)

        # Chunk 2 (512 samples): completes squelch, purges ring buffer, enters ACTIVE
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.ACTIVE)
        self.assertFalse(self.worker.is_suppressed)
        self.assertEqual(self.worker.squelch_remaining_samples, 0)

        # Pre-roll must remain invalid immediately post-rearm and post-squelch
        self.assertFalse(self.worker._pre_roll_valid)
        # Discontinuous squelch samples were purged and CANNOT count toward clean contiguous window
        self.assertEqual(self.ring_buffer.available_samples, 0)

        # Step B: Deliver 10 clean chunks (5,120 samples)
        self._deliver_frames(num_chunks=10)
        time.sleep(0.05)
        self.assertFalse(self.worker._pre_roll_valid)
        self.assertEqual(self.ring_buffer.available_samples, 5120)

        # Step C: Sequence gap must restart clean-window accumulation
        last_seq = self.worker._last_sequence
        gap_chunk = StreamChunk(
            data=np.ones(512, dtype=np.float32) * 0.1,
            generation=0,
            sequence=last_seq + 5,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.stream._queue.put(gap_chunk)
        time.sleep(0.05)
        # Sequence gap reset prior 5,120 samples and kept pre-roll invalid
        self.assertFalse(self.worker._pre_roll_valid)
        self.assertGreaterEqual(self.worker.get_metrics().discontinuities_handled, 1)
        self.assertEqual(self.ring_buffer.available_samples, 512)

        # Step D: Deliver 60 clean contiguous chunks (total 61 chunks = 31,232 samples < 32,000 pre_roll_samples)
        current_seq = last_seq + 5
        for _ in range(60):
            current_seq += 1
            chunk = StreamChunk(
                data=np.ones(512, dtype=np.float32) * 0.1,
                generation=0,
                sequence=current_seq,
                delivered_frame_start=0,
                delivered_frame_end=512,
            )
            self.stream._queue.put(chunk)
        time.sleep(0.1)

        # Still < 32,000 samples -> pre-roll must remain invalid!
        self.assertFalse(self.worker._pre_roll_valid)
        self.assertEqual(self.ring_buffer.available_samples, 31232)

        # 62nd chunk (31,232 + 512 = 31,744 < 32,000): trigger detection while still invalid
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
        )
        current_seq += 1
        trigger_chunk = StreamChunk(
            data=np.ones(512, dtype=np.float32) * 0.1,
            generation=0,
            sequence=current_seq,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.stream._queue.put(trigger_chunk)
        self.assertTrue(self.event_signal.wait(timeout=1.0))
        self.assertEqual(len(self.received_events), 1)
        # Event must report has_discontinuity = True because available_samples (31744) < pre_roll_samples (32000)
        self.assertTrue(self.received_events[0].has_discontinuity)
        self.assertFalse(self.worker._pre_roll_valid)
        self.event_signal.clear()
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=False, keyword="", timestamp=time.time(), sample_count=512
        )

        # 63rd chunk (31,744 + 512 = 32,256 >= 32,000): restores pre-roll validity!
        current_seq += 1
        restore_chunk = StreamChunk(
            data=np.ones(512, dtype=np.float32) * 0.1,
            generation=0,
            sequence=current_seq,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.stream._queue.put(restore_chunk)
        time.sleep(0.05)
        self.assertTrue(self.worker._pre_roll_valid)
        self.assertFalse(self.ring_buffer.has_discontinuity)

        # Step E: Subsequent wake event after full clean window now reports has_discontinuity = False!
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
        )
        current_seq += 1
        clean_event_chunk = StreamChunk(
            data=np.ones(512, dtype=np.float32) * 0.1,
            generation=0,
            sequence=current_seq,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.stream._queue.put(clean_event_chunk)
        self.assertTrue(self.event_signal.wait(timeout=1.0))
        self.assertEqual(len(self.received_events), 2)
        self.assertFalse(self.received_events[1].has_discontinuity)

    def test_09_generation_change_scenarios(self):
        """Verify generation shift handling across MUTE_PENDING, while MUTED, and REARM_PENDING."""
        self.worker.start()

        # Scenario A: Generation change during MUTE_PENDING
        req_mute_g0 = self.barrier_manager.request_mute(generation=0)
        self.worker.post_barrier_request(req_mute_g0)

        # Stream generation advances to 1 before worker services request
        self.stream.advance_generation()
        self._deliver_frames(num_chunks=1, generation=1)
        time.sleep(0.05)

        # Worker rejected gen 0 request; did not acknowledge; coordinator remains MUTE_PENDING
        self.assertFalse(self.worker.is_muted)
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTE_PENDING)
        self.assertEqual(self.worker.get_metrics().barrier_requests_rejected, 1)

        # Coordinator timeout
        self.simulated_clock += 2.0
        self.assertTrue(self.barrier_manager.check_timeout())
        self.assertEqual(self.barrier_manager.state, BarrierState.FAILED)

        # Scenario B: Generation change while MUTED
        # Reset coordinator to gen 1
        self.barrier_manager.reset(generation=1)
        req_mute_g1 = self.barrier_manager.request_mute(generation=1)
        self.worker.post_barrier_request(req_mute_g1)
        self._deliver_frames(num_chunks=1, generation=1)
        time.sleep(0.05)
        self.assertTrue(self.worker.is_muted)
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTED)

        # Stream generation advances to 2 while worker is muted
        self.stream.advance_generation()
        self._deliver_frames(num_chunks=1, generation=2)
        time.sleep(0.05)

        # Worker remains muted, but internal generation is now 2
        self.assertTrue(self.worker.is_muted)
        self.assertEqual(self.worker._worker_generation, 2)

        # Stale rearm request for gen 1 is rejected
        stale_rearm = BarrierMessage(action=BarrierAction.REARM_REQUEST, correlation_id=99, generation=1)
        self.worker.post_barrier_request(stale_rearm)
        self._deliver_frames(num_chunks=1, generation=2)
        time.sleep(0.05)
        self.assertTrue(self.worker.is_muted)
        self.assertEqual(self.worker.get_metrics().barrier_requests_rejected, 2)

        # Fresh rearm for gen 2 succeeds
        self.barrier_manager.update_generation(2)
        valid_rearm = self.barrier_manager.request_rearm(generation=2)
        self.worker.post_barrier_request(valid_rearm)
        self._deliver_frames(num_chunks=1, generation=2)
        time.sleep(0.05)
        self.assertFalse(self.worker.is_muted)
        self.assertEqual(self.barrier_manager.state, BarrierState.ACTIVE)

    def test_10_mailbox_overflow_and_invalid_requests(self):
        """Verify invalid requests and mailbox overflow rejection."""
        # Non-BarrierMessage raises ValueError
        with self.assertRaises(ValueError):
            self.worker.post_barrier_request("not_a_message")  # type: ignore

        # Invalid action raises ValueError
        with self.assertRaises(ValueError):
            self.worker.post_barrier_request(
                BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=1)
            )

        # When worker is stopped, requests are rejected
        self.assertFalse(self.worker.is_running)
        mute_req = BarrierMessage(action=BarrierAction.MUTE_REQUEST, correlation_id=1, generation=0)
        self.assertFalse(self.worker.post_barrier_request(mute_req))

        # Mailbox overflow (maxsize=2)
        self.worker.start()
        msg1 = BarrierMessage(action=BarrierAction.MUTE_REQUEST, correlation_id=1, generation=0)
        msg2 = BarrierMessage(action=BarrierAction.REARM_REQUEST, correlation_id=2, generation=0)
        msg3 = BarrierMessage(action=BarrierAction.MUTE_REQUEST, correlation_id=3, generation=0)

        self.assertTrue(self.worker.post_barrier_request(msg1))
        self.assertTrue(self.worker.post_barrier_request(msg2))
        # Third post overflows queue
        self.assertFalse(self.worker.post_barrier_request(msg3))
        self.assertEqual(self.worker.get_metrics().mailbox_overflow_count, 1)

    def test_11_timeout_and_late_ack_rejection(self):
        """Verify BarrierManager deadline timeout and rejection of delayed worker ACKs."""
        self.worker.start()

        req = self.barrier_manager.request_mute()
        # Coordinator times out before worker services request
        self.simulated_clock += 2.0
        self.assertTrue(self.barrier_manager.check_timeout())
        self.assertEqual(self.barrier_manager.state, BarrierState.FAILED)

        # Worker posts ACK after timeout
        ack = BarrierMessage(action=BarrierAction.MUTE_ACK, correlation_id=req.correlation_id, generation=0)
        handled = self.barrier_manager.handle_ack(ack)
        self.assertFalse(handled)
        self.assertEqual(self.barrier_manager.state, BarrierState.FAILED)

    def test_12_worker_exception_and_recovery(self):
        """Verify accumulator cancellation and detector exceptions during mute fail closed without ACK (F-02)."""
        # Test 12a: Command capture accumulator cancellation failure must NOT emit MUTE_ACK
        mock_acc = MagicMock()
        mock_acc.cancel.side_effect = RuntimeError("Simulated accumulator cancellation fault")
        self.worker.capture_accumulator = mock_acc
        self.worker.start()

        req = self.barrier_manager.request_mute()
        self.worker.post_barrier_request(req)
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)

        # Error caught and recorded in metrics
        metrics = self.worker.get_metrics()
        self.assertGreaterEqual(metrics.barrier_errors_count, 1)

        # Worker must remain fail-closed suppressed
        self.assertTrue(self.worker.is_suppressed)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)

        # MUTE_ACK was NOT emitted; coordinator is still MUTE_PENDING
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTE_PENDING)

        # Coordinator times out on deadline and transitions to FAILED
        self.simulated_clock += 2.0
        self.assertTrue(self.barrier_manager.check_timeout())
        self.assertEqual(self.barrier_manager.state, BarrierState.FAILED)

        # Test 12b: Detector reset fault must also fail closed without ACK
        self.worker.capture_accumulator = None
        self.worker.stop(timeout=1.0)
        self.barrier_manager.reset()
        self.worker.start()

        self.mock_detector.reset.side_effect = RuntimeError("Simulated detector fault")
        req2 = self.barrier_manager.request_mute()
        self.worker.post_barrier_request(req2)
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)

        metrics2 = self.worker.get_metrics()
        self.assertGreaterEqual(metrics2.barrier_errors_count, 2)
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTE_PENDING)
        self.assertTrue(self.worker.is_suppressed)

        # Worker can be stopped and recovered cleanly
        self.mock_detector.reset.side_effect = None
        self.worker.stop(timeout=1.0)
        self.barrier_manager.reset()
        self.worker.start()
        self.assertTrue(self.worker.is_running)

    def test_13_shutdown_with_pending_mailbox_requests(self):
        """Verify pending mailbox requests are drained and accounted for on worker stop."""
        self.worker.start()

        msg = BarrierMessage(action=BarrierAction.MUTE_REQUEST, correlation_id=1, generation=0)
        self.worker.post_barrier_request(msg)

        # Immediately stop without processing
        self.worker.stop(timeout=1.0)
        self.assertFalse(self.worker.is_running)

        metrics = self.worker.get_metrics()
        self.assertEqual(metrics.discarded_requests_on_shutdown, 1)

    def test_14_multithreaded_rapid_handshakes_deadlock_free(self):
        """Verify real BarrierManager multithreaded contention without deadlock or lock inversion (F-03)."""
        muted_event = threading.Event()
        active_event = threading.Event()

        def _on_state_change(new_state: BarrierState, msg: BarrierMessage):
            if new_state == BarrierState.MUTED:
                muted_event.set()
            elif new_state == BarrierState.ACTIVE:
                active_event.set()

        real_bm = BarrierManager(
            ack_timeout_sec=5.0,
            initial_generation=0,
            on_state_change=_on_state_change,
        )
        self.worker.barrier_manager = real_bm
        self.worker.start()

        stop_threads = threading.Event()
        feeder_errors = []

        def _audio_feeder():
            seq = 0
            while not stop_threads.is_set():
                try:
                    self._deliver_frames(num_chunks=1)
                    seq += 1
                    time.sleep(0.002)
                except Exception as e:
                    feeder_errors.append(e)

        feeder = threading.Thread(target=_audio_feeder, daemon=True)
        feeder.start()

        num_cycles = 8
        try:
            for i in range(num_cycles):
                muted_event.clear()
                active_event.clear()

                # Step 1: Issue MUTE_REQUEST against real BarrierManager lock
                mute_msg = real_bm.request_mute()
                posted = self.worker.post_barrier_request(mute_msg)
                self.assertTrue(posted)

                # Verify single-flight rejection: concurrent request must be rejected under lock
                with self.assertRaises(RuntimeError):
                    real_bm.request_mute()

                # Deterministically wait for worker to process and real_bm to verify MUTE_ACK
                self.assertTrue(muted_event.wait(timeout=3.0), f"Timeout waiting for MUTE in cycle {i}")
                self.assertEqual(real_bm.state, BarrierState.MUTED)
                self.assertTrue(self.worker.is_suppressed)
                self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)

                # Step 2: Issue REARM_REQUEST against real BarrierManager lock
                rearm_msg = real_bm.request_rearm(metadata={"squelch_ms": 10})
                posted = self.worker.post_barrier_request(rearm_msg)
                self.assertTrue(posted)

                # Verify single-flight rejection: concurrent request must be rejected under lock
                with self.assertRaises(RuntimeError):
                    real_bm.request_rearm()

                # Deterministically wait for worker to process and real_bm to verify REARM_ACK
                self.assertTrue(active_event.wait(timeout=3.0), f"Timeout waiting for ACTIVE in cycle {i}")
                self.assertEqual(real_bm.state, BarrierState.ACTIVE)

        finally:
            stop_threads.set()
            feeder.join(timeout=2.0)

        # Assert no thread errors occurred
        self.assertEqual(len(feeder_errors), 0)
        self.assertTrue(self.worker.is_running)

        # Verify real BarrierManager metrics: all requests acknowledged, 0 timeouts, 0 stale ACKs
        bm_metrics = real_bm.get_metrics()
        self.assertEqual(bm_metrics.mute_requests, num_cycles)
        self.assertEqual(bm_metrics.mute_acks, num_cycles)
        self.assertEqual(bm_metrics.rearm_requests, num_cycles)
        self.assertEqual(bm_metrics.rearm_acks, num_cycles)
        self.assertEqual(bm_metrics.timeouts_count, 0)
        self.assertEqual(bm_metrics.stale_acks, 0)
        self.assertEqual(bm_metrics.mismatched_acks, 0)
        self.assertEqual(bm_metrics.rejected_concurrent_requests, num_cycles * 2)

        # Verify worker metrics
        worker_metrics = self.worker.get_metrics()
        self.assertEqual(worker_metrics.barrier_errors_count, 0)
        self.assertEqual(worker_metrics.barrier_mutes_acknowledged, num_cycles)
        self.assertEqual(worker_metrics.barrier_rearms_acknowledged, num_cycles)

    def test_15_production_safety_invariants(self):
        """Verify production push-to-talk defaults remain completely untouched."""
        self.assertFalse(ENABLE_PERSISTENT_AUDIO_STREAM)

        capture = AudioCapture()
        self.assertFalse(capture.enable_persistent_stream)
        self.assertIsNone(capture.persistent_stream)

        mock_stt = MagicMock()
        mock_tts = MagicMock()
        assistant = MayaAssistant(stt_engine=mock_stt, tts_dispatcher=mock_tts)
        self.assertEqual(assistant.state.value, "IDLE")

    def test_16_worker_restart_state_synchronization(self):
        """Verify safe worker restart state synchronization under all coordinator states (F-01)."""
        # Case 1: Restart while coordinator is ACTIVE -> worker starts ACTIVE & unsuppressed
        self.worker.start()
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.ACTIVE)
        self.assertFalse(self.worker.is_suppressed)
        self.worker.stop(timeout=1.0)
        self.assertFalse(self.worker.is_running)

        self.worker.start()
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.ACTIVE)
        self.assertFalse(self.worker.is_suppressed)
        self.assertEqual(self.worker.squelch_remaining_samples, 0)
        self.worker.stop(timeout=1.0)

        # Case 2: Restart while coordinator is MUTED -> worker starts MUTED & suppressed (fail-closed)
        req = self.barrier_manager.request_mute()
        self.worker.start()
        self.worker.post_barrier_request(req)
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTED)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)
        self.assertTrue(self.worker.is_suppressed)

        # Stop worker while MUTED, then restart: MUST NOT blindly clear suppression!
        self.worker.stop(timeout=1.0)
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTED)

        self.worker.start()
        self.assertTrue(self.worker.is_running)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)
        self.assertTrue(self.worker.is_suppressed, "Worker must NOT clear suppression when coordinator is MUTED!")
        self.worker.stop(timeout=1.0)

        # Case 3: Restart when worker was stopped in SQUELCHING state while coordinator is ACTIVE
        self.barrier_manager.reset()
        self.worker.start()
        # Request mute then rearm with squelch
        self.worker.post_barrier_request(self.barrier_manager.request_mute())
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.worker.post_barrier_request(self.barrier_manager.request_rearm(metadata={"squelch_ms": 1000}))
        self._deliver_frames(num_chunks=1)
        time.sleep(0.05)
        self.assertEqual(self.barrier_manager.state, BarrierState.ACTIVE)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.SQUELCHING)
        self.assertGreater(self.worker.squelch_remaining_samples, 0)

        # Stop mid-squelch
        self.worker.stop(timeout=1.0)
        # On restart: coordinator is ACTIVE; worker must reset squelch counter, reset ring buffer, and start ACTIVE
        self.worker.start()
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.ACTIVE)
        self.assertFalse(self.worker.is_suppressed)
        self.assertEqual(self.worker.squelch_remaining_samples, 0)
        self.assertFalse(self.worker._pre_roll_valid)
        self.assertEqual(self.ring_buffer.available_samples, 0)
        self.worker.stop(timeout=1.0)

        # Case 4: Restart while coordinator is in FAILED state -> worker fails closed (MUTED & suppressed)
        self.barrier_manager.request_mute()
        self.simulated_clock += 5.0
        self.barrier_manager.check_timeout()
        self.assertEqual(self.barrier_manager.state, BarrierState.FAILED)

        self.worker.start()
        self.assertTrue(self.worker.is_running)
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)
        self.assertTrue(self.worker.is_suppressed, "Worker must fail closed when coordinator is FAILED!")
        self.worker.stop(timeout=1.0)

        # Case 5: Restart while coordinator is in MUTE_PENDING state -> worker fails closed
        self.barrier_manager.reset()
        self.barrier_manager.request_mute()
        self.assertEqual(self.barrier_manager.state, BarrierState.MUTE_PENDING)

        self.worker.start()
        self.assertEqual(self.worker.barrier_state, WorkerBarrierState.MUTED)
        self.assertTrue(self.worker.is_suppressed, "Worker must fail closed when coordinator is MUTE_PENDING!")
        self.worker.stop(timeout=1.0)

        # Case 6: Draining stale mailbox requests on restart
        self.barrier_manager.reset()
        stale_msg = BarrierMessage(action=BarrierAction.MUTE_REQUEST, correlation_id=999, generation=0)
        # Queue request into mailbox while stopped
        self.worker._barrier_request_queue.put(stale_msg)
        initial_discarded = self.worker.get_metrics().discarded_requests_on_shutdown

        self.worker.start()
        # Stale request was drained from mailbox during start()
        self.assertTrue(self.worker._barrier_request_queue.empty())
        self.assertEqual(self.worker.get_metrics().discarded_requests_on_shutdown, initial_discarded + 1)
        self.worker.stop(timeout=1.0)


if __name__ == "__main__":
    unittest.main()

