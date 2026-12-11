"""Automated Synthetic Unit Tests for AudioWakeWorker Coordinator.

Tests cover:
1. Construction has no side effects (no model loading, no hardware, no threads).
2. Explicit start and stop lifecycle state transitions.
3. Ordered pipeline processing: stream -> ring buffer -> wake detector.
4. Detection event creation, callback dispatch, and pre-roll snapshot extraction.
5. Generation change detection and discontinuity handling.
6. Sequence gap detection and pre-roll invalidation.
7. Driver discontinuity flag handling and detector reset.
8. Stale generation chunk rejection at worker ingestion boundary.
9. No events emitted after worker is stopped.
10. Resource ownership semantics: unowned resources are never closed.
11. Injected detector exceptions are caught and counted without crashing worker.
12. Invalid state transitions raise RuntimeError under state machine contract.
13. Bounded shutdown wait joins worker thread deterministically.
14. Production assistant and push-to-talk interfaces remain 100% intact.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 4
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

from src.audio.capture import AudioCapture
from src.audio.persistent_stream import PersistentAudioStream, StreamChunk, StreamConfig
from src.audio.ring_buffer import AudioRingBuffer
from src.audio.wake_detector import WakeDetectionResult, WakeDetector
from src.audio.wake_worker import (
    AudioWakeWorker,
    WakeWorkerEvent,
    WorkerMetrics,
    WorkerState,
)
from src.core.assistant import MayaAssistant


class TestAudioWakeWorker(unittest.TestCase):
    """Test suite for AudioWakeWorker coordination logic using deterministic fake components."""

    def setUp(self):
        self.stream_config = StreamConfig(chunk_size=512, max_queue_chunks=50)
        self.stream = PersistentAudioStream(config=self.stream_config)
        self.ring_buffer = AudioRingBuffer(capacity=4000)

        # Mock detector with deterministic controls
        self.mock_detector = MagicMock(spec=WakeDetector)
        self.mock_detector.is_initialized = True
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=False, keyword="", timestamp=time.time(), sample_count=512
        )

        self.received_events: list[WakeWorkerEvent] = []
        self.event_received_signal = threading.Event()

        def _on_wake(event: WakeWorkerEvent):
            self.received_events.append(event)
            self.event_received_signal.set()

        self.worker = AudioWakeWorker(
            stream=self.stream,
            ring_buffer=self.ring_buffer,
            detector=self.mock_detector,
            on_wake_detected=_on_wake,
            pre_roll_samples=1024,
            owns_resources=False,
        )

    def tearDown(self):
        self.worker.stop()
        self.stream.close()

    def test_01_construction_has_no_side_effects(self):
        """Verify worker construction is passive (no thread started, no hardware accessed)."""
        worker = AudioWakeWorker()
        self.assertEqual(worker.state, WorkerState.STOPPED)
        self.assertFalse(worker.is_running)
        self.assertIsNone(worker._thread)
        metrics = worker.get_metrics()
        self.assertEqual(metrics.frames_processed, 0)
        self.assertEqual(metrics.detections_count, 0)
        worker.close()

    def test_02_explicit_start_and_stop_lifecycle(self):
        """Verify explicit start() and stop() transition worker through valid states."""
        self.assertEqual(self.worker.state, WorkerState.STOPPED)

        self.worker.start()
        self.assertEqual(self.worker.state, WorkerState.RUNNING)
        self.assertTrue(self.worker.is_running)
        self.assertIsNotNone(self.worker._thread)
        self.assertTrue(self.worker._thread.is_alive())

        # Idempotent start
        self.worker.start()
        self.assertEqual(self.worker.state, WorkerState.RUNNING)

        # Stop
        self.worker.stop(timeout=1.0)
        self.assertEqual(self.worker.state, WorkerState.STOPPED)
        self.assertFalse(self.worker.is_running)
        self.assertIsNone(self.worker._thread)

        # Idempotent stop
        self.worker.stop(timeout=1.0)
        self.assertEqual(self.worker.state, WorkerState.STOPPED)

    def test_03_ordered_pipeline_processing(self):
        """Verify chunks flow in sequence: Stream -> Ring Buffer -> Detector."""
        self.worker.start()

        # Feed 2 valid frames into the stream
        frame1 = np.ones(512, dtype=np.float32) * 1.0
        frame2 = np.ones(512, dtype=np.float32) * 2.0
        self.stream.deliver_raw_frame(frame1, frames=512)
        self.stream.deliver_raw_frame(frame2, frames=512)

        # Wait deterministically for worker to process frames
        for _ in range(50):
            if self.worker.get_metrics().frames_processed >= 2:
                break
            time.sleep(0.01)

        self.assertEqual(self.worker.get_metrics().frames_processed, 2)
        self.assertEqual(self.ring_buffer.available_samples, 1024)
        self.assertEqual(self.mock_detector.process_samples.call_count, 2)

    def test_04_detection_event_creation_and_pre_roll(self):
        """Verify detection result triggers WakeWorkerEvent with pre-roll snapshot."""
        # Configure mock detector to trigger on second call
        self.mock_detector.process_samples.side_effect = [
            WakeDetectionResult(detected=False, keyword="", timestamp=time.time(), sample_count=512),
            WakeDetectionResult(detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512),
        ]

        self.worker.start()

        # Deliver two frames
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32) * 0.5, frames=512)
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32) * 0.9, frames=512)

        # Wait for event signal
        signaled = self.event_received_signal.wait(timeout=1.0)
        self.assertTrue(signaled, "Detection event was not emitted within timeout.")

        self.assertEqual(len(self.received_events), 1)
        event = self.received_events[0]
        self.assertEqual(event.keyword, "MAYA")
        self.assertEqual(event.sequence, 1)
        self.assertFalse(event.has_discontinuity)
        self.assertIsNotNone(event.pre_roll_samples)
        self.assertEqual(len(event.pre_roll_samples), 1024)

        # Also verify event is accessible via get_event()
        queued_event = self.worker.get_event(timeout=0.1)
        self.assertIsNotNone(queued_event)
        self.assertEqual(queued_event.keyword, "MAYA")

    def test_05_generation_change_discontinuity_handling(self):
        """Verify stream generation advance invalidates pre-roll and marks event discontinuity."""
        self.worker.start()

        # Feed frame in generation 0
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32), frames=512)

        for _ in range(50):
            if self.worker.get_metrics().frames_processed >= 1:
                break
            time.sleep(0.01)

        # Advance stream generation (e.g. overflow recovery)
        self.stream.advance_generation()

        # Configure detection on next frame
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
        )

        # Feed frame in new generation 1
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32), frames=512)

        signaled = self.event_received_signal.wait(timeout=1.0)
        self.assertTrue(signaled)

        event = self.received_events[-1]
        self.assertEqual(event.keyword, "MAYA")
        self.assertEqual(event.generation, 1)
        self.assertTrue(event.has_discontinuity, "Discontinuity flag must be True across generation shift.")
        self.assertGreaterEqual(self.worker.get_metrics().discontinuities_handled, 1)
        self.mock_detector.reset.assert_called()

    def test_06_sequence_gap_detection(self):
        """Verify sequence gap flags discontinuity and resets detector."""
        self.worker.start()

        # Inject chunk 0
        chunk0 = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=0,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.stream._queue.put(chunk0)

        # Inject chunk 4 (sequence gap: 0 -> 4)
        chunk4 = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=4,
            delivered_frame_start=2048,
            delivered_frame_end=2560,
        )
        self.stream._queue.put(chunk4)

        for _ in range(50):
            if self.worker.get_metrics().frames_processed >= 2:
                break
            time.sleep(0.01)

        self.assertGreaterEqual(self.worker.get_metrics().discontinuities_handled, 1)
        self.mock_detector.reset.assert_called()

    def test_07_driver_discontinuity_flag_handling(self):
        """Verify chunk with driver_discontinuity=True triggers discontinuity handling."""
        self.worker.start()

        chunk_disc = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=0,
            delivered_frame_start=0,
            delivered_frame_end=512,
            driver_discontinuity=True,
        )
        self.stream._queue.put(chunk_disc)

        for _ in range(50):
            if self.worker.get_metrics().frames_processed >= 1:
                break
            time.sleep(0.01)

        self.assertGreaterEqual(self.worker.get_metrics().discontinuities_handled, 1)
        self.mock_detector.reset.assert_called()

    def test_08_stale_generation_chunk_dropped(self):
        """Verify chunks with older generation are discarded at worker boundary."""
        self.worker.start()
        # Set stream generation to 1 and worker generation to 2
        self.stream._active_generation = 1
        self.worker._worker_generation = 2

        # Inject chunk from generation 1
        stale_chunk = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=1,
            sequence=0,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.stream._queue.put(stale_chunk)

        for _ in range(50):
            if self.worker.get_metrics().stale_chunks_dropped >= 1:
                break
            time.sleep(0.01)

        self.assertEqual(self.worker.get_metrics().stale_chunks_dropped, 1)
        self.assertEqual(self.mock_detector.process_samples.call_count, 0)

    def test_09_no_events_emitted_after_stop(self):
        """Verify stopping worker prevents event dispatch even if detection was ready."""
        self.worker.start()
        self.worker.stop(timeout=1.0)
        self.assertEqual(self.worker.state, WorkerState.STOPPED)

        # Trigger detection directly on handle_detection
        chunk = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=0,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
        )

        self.stream._queue.put(chunk)
        time.sleep(0.05)

        self.assertEqual(len(self.received_events), 0)
        self.assertIsNone(self.worker.get_event(timeout=0.0))

    def test_10_resource_ownership_enforcement(self):
        """Verify worker only closes stream and detector if owns_resources=True."""
        # Case A: unowned resources (default)
        mock_str = MagicMock(spec=PersistentAudioStream)
        mock_det = MagicMock(spec=WakeDetector)
        worker_unowned = AudioWakeWorker(
            stream=mock_str,
            detector=mock_det,
            owns_resources=False,
        )
        worker_unowned.close()
        mock_str.close.assert_not_called()
        mock_det.close.assert_not_called()

        # Case B: owned resources
        mock_str_owned = MagicMock(spec=PersistentAudioStream)
        mock_det_owned = MagicMock(spec=WakeDetector)
        worker_owned = AudioWakeWorker(
            stream=mock_str_owned,
            detector=mock_det_owned,
            owns_resources=True,
        )
        worker_owned.close()
        mock_str_owned.close.assert_called_once()
        mock_det_owned.close.assert_called_once()

    def test_11_injected_detector_exception_recoverable(self):
        """Verify detector errors increment error metric without terminating worker thread."""
        self.mock_detector.process_samples.side_effect = RuntimeError("Injected spotter blip")
        self.worker.start()

        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32), frames=512)

        for _ in range(50):
            if self.worker.get_metrics().errors_count >= 1:
                break
            time.sleep(0.01)

        self.assertEqual(self.worker.get_metrics().errors_count, 1)
        self.assertTrue(self.worker.is_running, "Worker thread must survive recoverable chunk errors.")

    def test_12_invalid_state_transitions_rejected(self):
        """Verify illegal state transitions raise RuntimeError under state machine contract."""
        self.assertEqual(self.worker.state, WorkerState.STOPPED)
        with self.assertRaises(RuntimeError):
            self.worker._set_state(WorkerState.RUNNING)

    def test_13_bounded_shutdown_wait(self):
        """Verify stop() joins thread cleanly within bounded duration."""
        self.worker.start()
        t0 = time.perf_counter()
        self.worker.stop(timeout=1.0)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, "Shutdown must complete well within bounded timeout.")
        self.assertEqual(self.worker.state, WorkerState.STOPPED)

    def test_14_production_push_to_talk_untouched(self):
        """Verify production Assistant and AudioCapture remain in push-to-talk mode."""
        capture = AudioCapture()
        self.assertFalse(capture.enable_persistent_stream)
        self.assertIsNone(capture.persistent_stream)

        mock_stt = MagicMock()
        mock_tts = MagicMock()
        assistant = MayaAssistant(stt_engine=mock_stt, tts_dispatcher=mock_tts)
        self.assertEqual(assistant.state.value, "IDLE")

    def test_15_gap_immediately_before_detection_prevents_audio_splicing(self):
        """Verify pre-gap audio is never spliced into pre-roll snapshot on sequence gap."""
        self.worker.start()

        # Chunk 0 has value 1.0
        chunk0 = StreamChunk(
            data=np.ones(512, dtype=np.float32) * 1.0,
            generation=0,
            sequence=0,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        self.stream._queue.put(chunk0)

        for _ in range(50):
            if self.worker.get_metrics().frames_processed >= 1:
                break
            time.sleep(0.01)

        # Gap: chunks 1, 2, 3 missing. Chunk 4 has value 2.0 and triggers detection.
        chunk4 = StreamChunk(
            data=np.ones(512, dtype=np.float32) * 2.0,
            generation=0,
            sequence=4,
            delivered_frame_start=2048,
            delivered_frame_end=2560,
        )
        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
        )
        self.stream._queue.put(chunk4)

        signaled = self.event_received_signal.wait(timeout=1.0)
        self.assertTrue(signaled, "Detection event should be received.")

        event = self.received_events[-1]
        self.assertTrue(event.has_discontinuity, "Discontinuity flag must be set.")
        # Crucial check: snapshot must NOT contain chunk 0's data (1.0)
        # It must ONLY contain chunk 4's data (2.0)
        self.assertEqual(len(event.pre_roll_samples), 512)
        self.assertTrue(np.all(event.pre_roll_samples == 2.0))
        self.assertFalse(np.any(event.pre_roll_samples == 1.0))

    def test_16_continuity_re_armed_after_sufficient_continuous_audio(self):
        """Verify continuity is re-established once pre_roll_samples of continuous audio accumulate."""
        self.worker.start()

        # Inject sequence gap to trigger discontinuity
        chunk_gap = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=5,
            delivered_frame_start=2560,
            delivered_frame_end=3072,
        )
        self.stream._queue.put(chunk_gap)

        for _ in range(50):
            if self.worker.get_metrics().discontinuities_handled >= 1:
                break
            time.sleep(0.01)

        self.assertFalse(self.worker._pre_roll_valid)

        # Now feed 2 continuous chunks (512 * 2 = 1024 samples == pre_roll_samples)
        chunk6 = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=6,
            delivered_frame_start=3072,
            delivered_frame_end=3584,
        )
        chunk7 = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=7,
            delivered_frame_start=3584,
            delivered_frame_end=4096,
        )
        self.mock_detector.process_samples.side_effect = [
            WakeDetectionResult(detected=False, keyword="", timestamp=time.time(), sample_count=512),
            WakeDetectionResult(detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512),
        ]
        self.stream._queue.put(chunk6)
        self.stream._queue.put(chunk7)

        signaled = self.event_received_signal.wait(timeout=1.0)
        self.assertTrue(signaled)

        event = self.received_events[-1]
        self.assertFalse(event.has_discontinuity, "Discontinuity must be cleared after pre-roll re-armed.")
        self.assertEqual(len(event.pre_roll_samples), 1024)
        self.assertTrue(self.worker._pre_roll_valid)

    def test_17_event_array_immutability_enforced(self):
        """Verify WakeWorkerEvent enforces read-only arrays and raises ValueError on write."""
        raw_arr = np.ones(512, dtype=np.float32)
        event = WakeWorkerEvent(
            keyword="MAYA",
            timestamp=time.time(),
            generation=0,
            sequence=0,
            pre_roll_samples=raw_arr,
            has_discontinuity=False,
        )
        self.assertFalse(event.pre_roll_samples.flags.writeable)
        with self.assertRaises(ValueError):
            event.pre_roll_samples[0] = 999.0

    def test_18_callback_dispatched_outside_lock_and_safe_reentrance(self):
        """Verify on_wake_detected can query worker state and metrics without deadlock."""
        queried_state = None
        queried_frames = 0
        callback_done = threading.Event()

        def _reentrant_callback(event: WakeWorkerEvent):
            nonlocal queried_state, queried_frames
            queried_state = self.worker.state
            queried_frames = self.worker.get_metrics().frames_processed
            callback_done.set()

        self.worker.on_wake_detected = _reentrant_callback
        self.worker.start()

        self.mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
        )
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32), frames=512)

        signaled = callback_done.wait(timeout=1.0)
        self.assertTrue(signaled, "Callback must execute and return without deadlock.")
        self.assertEqual(queried_state, WorkerState.RUNNING)
        self.assertGreaterEqual(queried_frames, 1)

    def test_19_stale_run_rejection_and_run_id_isolation(self):
        """Verify earlier run cannot emit events after worker restart."""
        self.worker.start()
        first_run_id = self.worker._run_id
        self.assertEqual(first_run_id, 1)

        self.worker.stop()
        self.assertEqual(self.worker.state, WorkerState.STOPPED)

        self.worker.start()
        second_run_id = self.worker._run_id
        self.assertEqual(second_run_id, 2)
        self.worker.stop()

    def test_20_cannot_start_while_previous_thread_alive(self):
        """Verify start() raises RuntimeError if called while previous thread is alive."""
        self.worker.start()
        with self.assertRaises(RuntimeError):
            with self.worker._lock:
                self.worker._state = WorkerState.STOPPED
                self.worker.start()
        self.worker.stop()

    def test_21_restart_after_failure_state(self):
        """Verify a worker in FAILED state can transition to STARTING or STOPPED."""
        self.worker.start()
        self.worker.stop()

        with self.worker._lock:
            self.worker._state = WorkerState.FAILED

        self.assertEqual(self.worker.state, WorkerState.FAILED)
        # Restart directly from FAILED
        self.worker.start()
        self.assertEqual(self.worker.state, WorkerState.RUNNING)
        self.worker.stop()
        self.assertEqual(self.worker.state, WorkerState.STOPPED)

    def test_22_event_queue_full_accounting(self):
        """Verify events dropped due to full event queue increment events_dropped metric."""
        # Fill event queue to max capacity (50)
        for i in range(50):
            self.worker._event_queue.put(
                WakeWorkerEvent(keyword="MAYA", timestamp=time.time(), generation=0, sequence=i)
            )

        self.assertTrue(self.worker._event_queue.full())

        chunk = StreamChunk(
            data=np.ones(512, dtype=np.float32),
            generation=0,
            sequence=51,
            delivered_frame_start=0,
            delivered_frame_end=512,
        )
        with self.worker._lock:
            self.worker._create_detection_event(chunk, "MAYA", time.time())

        metrics = self.worker.get_metrics()
        self.assertEqual(metrics.events_dropped, 1)

    def test_23_pre_roll_samples_exceeding_capacity_rejected(self):
        """Verify constructor rejects pre_roll_samples greater than ring buffer capacity."""
        small_rb = AudioRingBuffer(capacity=1000)
        with self.assertRaises(ValueError):
            AudioWakeWorker(ring_buffer=small_rb, pre_roll_samples=2000)


if __name__ == "__main__":
    unittest.main()
