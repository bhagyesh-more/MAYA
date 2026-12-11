"""Deterministic Synthetic Unit Tests for Post-Wake CommandCaptureAccumulator.

Validates:
1. Passive construction with no side effects.
2. Valid wake-event acceptance and state transition.
3. Speech onset detection before the deadline.
4. No speech before timeout (strict fallback discard).
5. Trailing silence endpointing.
6. Maximum utterance duration budget limit and truncation.
7. Invalid frame shapes, chunk sizes, and config validations.
8. Discontinuity tracking during active capture.
9. Invalid or discontinuous pre-roll handling and safe combination.
10. Physical array immutability on output CapturedUtterance.
11. Bounded output queue behavior and observable drop accounting.
12. Duplicate wake-event handling (awaiting vs capturing).
13. Explicit cancellation and reset semantics.
14. Deterministic sample boundary timing calculations.
15. Seamless single-thread coordination with AudioWakeWorker (zero competing consumers).
16. Production assistant and push-to-talk defaults remain 100% untouched.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 5
"""

from pathlib import Path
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
from src.audio.capture import AudioCapture
from src.audio.command_capture import (
    CaptureState,
    CapturedUtterance,
    CommandCaptureAccumulator,
    CommandCaptureConfig,
    calculate_rms,
)
from src.audio.persistent_stream import PersistentAudioStream, StreamChunk, StreamConfig
from src.audio.ring_buffer import AudioRingBuffer
from src.audio.wake_detector import WakeDetectionResult, WakeDetector
from src.audio.wake_worker import AudioWakeWorker, WakeWorkerEvent
from src.core.assistant import MayaAssistant


class TestCommandCaptureAccumulator(unittest.TestCase):
    """Synthetic unit tests for CommandCaptureAccumulator."""

    def setUp(self):
        self.config = CommandCaptureConfig(
            sample_rate=16000,
            chunk_size=512,
            speech_onset_timeout_sec=0.096,  # 3 chunks @ 512 samples = 96 ms
            trailing_silence_sec=0.064,      # 2 chunks @ 512 samples = 64 ms
            max_utterance_sec=0.192,         # 6 chunks @ 512 samples = 192 ms
            speech_onset_threshold=0.015,
            silence_threshold=0.008,
            queue_maxsize=3,
        )
        self.accumulator = CommandCaptureAccumulator(config=self.config)

    def _make_chunk(
        self,
        sequence: int,
        amplitude: float = 0.0,
        generation: int = 0,
        driver_disc: bool = False,
    ) -> StreamChunk:
        """Helper to create a deterministic 512-sample StreamChunk."""
        data = np.ones(512, dtype=np.float32) * amplitude
        data.flags.writeable = False
        return StreamChunk(
            data=data,
            generation=generation,
            sequence=sequence,
            delivered_frame_start=sequence * 512,
            delivered_frame_end=(sequence + 1) * 512,
            driver_discontinuity=driver_disc,
        )

    def _make_wake_event(
        self,
        keyword: str = "MAYA",
        generation: int = 0,
        sequence: int = 0,
        has_discontinuity: bool = False,
        pre_roll_samples: int = 1024,
    ) -> WakeWorkerEvent:
        """Helper to create a deterministic WakeWorkerEvent."""
        pr = np.ones(pre_roll_samples, dtype=np.float32) * 0.1
        pr.flags.writeable = False
        return WakeWorkerEvent(
            keyword=keyword,
            timestamp=time.time(),
            generation=generation,
            sequence=sequence,
            pre_roll_samples=pr,
            has_discontinuity=has_discontinuity,
        )

    def test_01_passive_construction_no_side_effects(self):
        """Verify construction creates no threads, queues are empty, state is IDLE."""
        acc = CommandCaptureAccumulator()
        self.assertEqual(acc.state, CaptureState.IDLE)
        self.assertFalse(acc.is_active)
        self.assertIsNone(acc.get_utterance())
        metrics = acc.get_metrics()
        self.assertEqual(metrics.utterances_emitted, 0)
        self.assertEqual(metrics.chunks_processed, 0)

    def test_02_valid_wake_event_acceptance(self):
        """Verify accept_wake_event transitions accumulator from IDLE to AWAITING_SPEECH."""
        event = self._make_wake_event()
        accepted = self.accumulator.accept_wake_event(event)
        self.assertTrue(accepted)
        self.assertEqual(self.accumulator.state, CaptureState.AWAITING_SPEECH)
        self.assertTrue(self.accumulator.is_active)

        # Non-event is rejected
        self.assertFalse(self.accumulator.accept_wake_event("not_an_event"))  # type: ignore

    def test_03_speech_onset_before_deadline(self):
        """Verify speech chunk transitions state to CAPTURING_COMMAND before timeout."""
        self.accumulator.accept_wake_event(self._make_wake_event(sequence=10))

        # Chunk 11: silent (RMS = 0.0) -> stays AWAITING_SPEECH
        chunk1 = self._make_chunk(sequence=11, amplitude=0.0)
        res1 = self.accumulator.process_chunk(chunk1)
        self.assertIsNone(res1)
        self.assertEqual(self.accumulator.state, CaptureState.AWAITING_SPEECH)

        # Chunk 12: speech (amplitude 0.5, RMS = 0.5 > 0.015) -> transitions to CAPTURING_COMMAND
        chunk2 = self._make_chunk(sequence=12, amplitude=0.5)
        res2 = self.accumulator.process_chunk(chunk2)
        self.assertIsNone(res2)
        self.assertEqual(self.accumulator.state, CaptureState.CAPTURING_COMMAND)
        self.assertEqual(self.accumulator.get_metrics().speech_onsets_detected, 1)

    def test_04_no_speech_before_timeout(self):
        """Verify silence exceeding onset timeout transitions to TIMEOUT and resets to IDLE."""
        self.accumulator.accept_wake_event(self._make_wake_event(sequence=0))

        # Config timeout is 3 chunks (96 ms). Feed 3 silent chunks.
        for seq in range(1, 4):
            self.accumulator.process_chunk(self._make_chunk(sequence=seq, amplitude=0.0))

        # After 3 silent chunks (1536 samples == 96 ms), timeout triggers
        self.assertEqual(self.accumulator.state, CaptureState.IDLE)
        self.assertFalse(self.accumulator.is_active)
        self.assertEqual(self.accumulator.get_metrics().timeouts_count, 1)
        self.assertIsNone(self.accumulator.get_utterance())  # Strict fallback: no utterance emitted

    def test_05_trailing_silence_endpoint(self):
        """Verify trailing silence duration finalizes utterance and enqueues CapturedUtterance."""
        self.accumulator.accept_wake_event(self._make_wake_event(sequence=0))

        # Onset with speech chunk
        self.accumulator.process_chunk(self._make_chunk(sequence=1, amplitude=0.3))
        self.assertEqual(self.accumulator.state, CaptureState.CAPTURING_COMMAND)

        # One more speech chunk
        self.accumulator.process_chunk(self._make_chunk(sequence=2, amplitude=0.3))

        # Trailing silence required = 2 chunks (64 ms).
        # Feed 1 silent chunk: capture continues
        res1 = self.accumulator.process_chunk(self._make_chunk(sequence=3, amplitude=0.0))
        self.assertIsNone(res1)
        self.assertEqual(self.accumulator.state, CaptureState.CAPTURING_COMMAND)

        # Feed 2nd silent chunk: endpoint reached!
        res2 = self.accumulator.process_chunk(self._make_chunk(sequence=4, amplitude=0.0))
        self.assertIsNotNone(res2)
        self.assertIsInstance(res2, CapturedUtterance)
        self.assertFalse(res2.is_truncated)
        self.assertEqual(res2.trailing_silence_samples, 1024)
        self.assertEqual(res2.end_sequence, 4)

        # Accumulator returned to IDLE
        self.assertEqual(self.accumulator.state, CaptureState.IDLE)

        # Can extract from queue
        queued = self.accumulator.get_utterance()
        self.assertEqual(queued, res2)

    def test_06_maximum_utterance_duration_and_truncation(self):
        """Verify exceeding max duration enforces budget limit and marks utterance truncated."""
        self.accumulator.accept_wake_event(self._make_wake_event(sequence=0))

        # Max utterance is 6 chunks (192 ms). Feed 6 continuous speech chunks.
        utterance = None
        for seq in range(1, 7):
            res = self.accumulator.process_chunk(self._make_chunk(sequence=seq, amplitude=0.4))
            if res is not None:
                utterance = res

        self.assertIsNotNone(utterance, "Utterance must be finalized upon reaching max duration.")
        self.assertTrue(utterance.is_truncated)
        self.assertEqual(self.accumulator.get_metrics().truncations_count, 1)
        self.assertEqual(self.accumulator.state, CaptureState.IDLE)

    def test_07_invalid_frame_shape_and_config_validation(self):
        """Verify invalid frames and configurations raise ValueError without corrupting state."""
        # Non-StreamChunk
        with self.assertRaises(ValueError):
            self.accumulator.process_chunk("invalid")  # type: ignore

        # Wrong chunk size (256 instead of 512)
        bad_chunk = StreamChunk(
            data=np.ones(256, dtype=np.float32),
            generation=0,
            sequence=1,
            delivered_frame_start=0,
            delivered_frame_end=256,
        )
        with self.assertRaises(ValueError):
            self.accumulator.process_chunk(bad_chunk)

        # Invalid configs
        with self.assertRaises(ValueError):
            CommandCaptureConfig(sample_rate=-1)
        with self.assertRaises(ValueError):
            CommandCaptureConfig(speech_onset_timeout_sec=0)
        with self.assertRaises(ValueError):
            CommandCaptureConfig(max_utterance_sec=1.0, trailing_silence_sec=2.0)

    def test_08_discontinuity_during_capture(self):
        """Verify sequence gap or driver flag sets has_discontinuity on final utterance."""
        self.accumulator.accept_wake_event(self._make_wake_event(sequence=0, has_discontinuity=False))

        # Speech onset
        self.accumulator.process_chunk(self._make_chunk(sequence=1, amplitude=0.5))

        # Sequence gap: skip sequences 2 and 3, jump to 4
        self.accumulator.process_chunk(self._make_chunk(sequence=4, amplitude=0.5))

        # Trailing silence (2 chunks: 5 and 6)
        self.accumulator.process_chunk(self._make_chunk(sequence=5, amplitude=0.0))
        utt = self.accumulator.process_chunk(self._make_chunk(sequence=6, amplitude=0.0))

        self.assertIsNotNone(utt)
        self.assertTrue(utt.has_discontinuity, "Discontinuity during capture must be latched.")
        self.assertGreaterEqual(self.accumulator.get_metrics().discontinuities_handled, 1)

    def test_09_invalid_or_discontinuous_preroll_handling(self):
        """Verify discontinuous pre-roll prevents silent concatenation in get_combined_audio()."""
        # Wake event flagged as discontinuous
        disc_event = self._make_wake_event(has_discontinuity=True)
        self.accumulator.accept_wake_event(disc_event)

        # Clean command
        self.accumulator.process_chunk(self._make_chunk(sequence=1, amplitude=0.5))
        self.accumulator.process_chunk(self._make_chunk(sequence=2, amplitude=0.0))
        utt = self.accumulator.process_chunk(self._make_chunk(sequence=3, amplitude=0.0))

        self.assertIsNotNone(utt)
        self.assertTrue(utt.has_discontinuity)

        # Pre-roll is accessible as a separate concept
        self.assertIsNotNone(utt.pre_roll_samples)
        self.assertIsNotNone(utt.command_samples)

        # Silent joining across known gap raises ValueError
        with self.assertRaises(ValueError):
            utt.get_combined_audio(allow_discontinuous=False)

        # Explicit override permits joining
        combined = utt.get_combined_audio(allow_discontinuous=True)
        self.assertEqual(len(combined), len(utt.pre_roll_samples) + len(utt.command_samples))

    def test_10_immutable_output_arrays(self):
        """Verify CapturedUtterance audio arrays cannot be mutated in place."""
        self.accumulator.accept_wake_event(self._make_wake_event())
        self.accumulator.process_chunk(self._make_chunk(sequence=1, amplitude=0.5))
        self.accumulator.process_chunk(self._make_chunk(sequence=2, amplitude=0.0))
        utt = self.accumulator.process_chunk(self._make_chunk(sequence=3, amplitude=0.0))

        self.assertIsNotNone(utt)
        self.assertFalse(utt.command_samples.flags.writeable)
        with self.assertRaises(ValueError):
            utt.command_samples[0] = 999.0

        if utt.pre_roll_samples is not None:
            self.assertFalse(utt.pre_roll_samples.flags.writeable)
            with self.assertRaises(ValueError):
                utt.pre_roll_samples[0] = 999.0

    def test_11_bounded_queue_behavior_and_drop_metrics(self):
        """Verify output queue drops items when full and increments utterances_dropped."""
        # Queue maxsize is 3. Emit 3 utterances.
        for i in range(3):
            self.accumulator.accept_wake_event(self._make_wake_event(sequence=i * 10))
            self.accumulator.process_chunk(self._make_chunk(sequence=i * 10 + 1, amplitude=0.5))
            self.accumulator.process_chunk(self._make_chunk(sequence=i * 10 + 2, amplitude=0.0))
            self.accumulator.process_chunk(self._make_chunk(sequence=i * 10 + 3, amplitude=0.0))

        self.assertEqual(self.accumulator._utterance_queue.qsize(), 3)
        self.assertEqual(self.accumulator.get_metrics().utterances_dropped, 0)

        # 4th utterance: queue is full
        self.accumulator.accept_wake_event(self._make_wake_event(sequence=40))
        self.accumulator.process_chunk(self._make_chunk(sequence=41, amplitude=0.5))
        self.accumulator.process_chunk(self._make_chunk(sequence=42, amplitude=0.0))
        self.accumulator.process_chunk(self._make_chunk(sequence=43, amplitude=0.0))

        self.assertEqual(self.accumulator.get_metrics().utterances_dropped, 1)

    def test_12_duplicate_wake_events(self):
        """Verify duplicate wake event handling in AWAITING vs CAPTURING states."""
        # Case A: duplicate while AWAITING_SPEECH -> re-anchors
        self.accumulator.accept_wake_event(self._make_wake_event(keyword="MAYA", sequence=0))
        self.assertEqual(self.accumulator.state, CaptureState.AWAITING_SPEECH)

        accepted_dup = self.accumulator.accept_wake_event(
            self._make_wake_event(keyword="HEY MAYA", sequence=5)
        )
        self.assertTrue(accepted_dup)
        self.assertEqual(self.accumulator.state, CaptureState.AWAITING_SPEECH)
        self.assertEqual(self.accumulator.get_metrics().duplicate_wakes_handled, 1)

        # Case B: duplicate while CAPTURING_COMMAND -> ignored
        self.accumulator.process_chunk(self._make_chunk(sequence=6, amplitude=0.5))
        self.assertEqual(self.accumulator.state, CaptureState.CAPTURING_COMMAND)

        accepted_during_cap = self.accumulator.accept_wake_event(
            self._make_wake_event(keyword="MAYA", sequence=7)
        )
        self.assertFalse(accepted_during_cap)
        self.assertEqual(self.accumulator.state, CaptureState.CAPTURING_COMMAND)
        self.assertEqual(self.accumulator.get_metrics().duplicate_wakes_handled, 2)

    def test_13_cancellation_and_reset(self):
        """Verify cancel() and reset() cleanly return to IDLE and clear resources."""
        self.accumulator.accept_wake_event(self._make_wake_event())
        self.accumulator.process_chunk(self._make_chunk(sequence=1, amplitude=0.5))
        self.assertEqual(self.accumulator.state, CaptureState.CAPTURING_COMMAND)

        self.accumulator.cancel()
        self.assertEqual(self.accumulator.state, CaptureState.IDLE)
        self.assertEqual(self.accumulator.get_metrics().cancellations_count, 1)

        # Reset clears unconsumed queue items
        self.accumulator.accept_wake_event(self._make_wake_event())
        self.accumulator.process_chunk(self._make_chunk(sequence=1, amplitude=0.5))
        self.accumulator.process_chunk(self._make_chunk(sequence=2, amplitude=0.0))
        self.accumulator.process_chunk(self._make_chunk(sequence=3, amplitude=0.0))
        self.assertIsNotNone(self.accumulator.get_utterance(timeout=0.0))

        self.accumulator.reset()
        self.assertIsNone(self.accumulator.get_utterance(timeout=0.0))
        self.assertEqual(self.accumulator.state, CaptureState.IDLE)

    def test_14_deterministic_boundary_timing(self):
        """Verify sample boundaries and durations match exact arithmetic expectations."""
        self.accumulator.accept_wake_event(self._make_wake_event(sequence=0))

        # 1 chunk speech + 2 chunks silence = 3 chunks = 1536 samples
        self.accumulator.process_chunk(self._make_chunk(sequence=1, amplitude=0.3))
        self.accumulator.process_chunk(self._make_chunk(sequence=2, amplitude=0.0))
        utt = self.accumulator.process_chunk(self._make_chunk(sequence=3, amplitude=0.0))

        self.assertIsNotNone(utt)
        self.assertEqual(len(utt.command_samples), 1536)
        expected_duration = 1536 / 16000.0
        self.assertAlmostEqual(utt.capture_duration_sec, expected_duration, places=5)
        self.assertEqual(utt.trailing_silence_samples, 1024)

    def test_15_integration_with_wake_worker_single_thread_handoff(self):
        """Verify AudioWakeWorker and CommandCaptureAccumulator coordinate with zero competing consumers."""
        stream = PersistentAudioStream(config=StreamConfig(chunk_size=512))
        ring_buffer = AudioRingBuffer(capacity=4000)
        mock_detector = MagicMock(spec=WakeDetector)
        mock_detector.is_initialized = True
        mock_detector.process_samples.return_value = WakeDetectionResult(
            detected=False, keyword="", timestamp=time.time(), sample_count=512
        )

        acc = CommandCaptureAccumulator(
            config=CommandCaptureConfig(
                speech_onset_timeout_sec=0.5,
                trailing_silence_sec=0.064,
                max_utterance_sec=1.0,
            )
        )

        # Worker coordinates stream, ring buffer, detector, and delivers chunks via on_chunk
        worker = AudioWakeWorker(
            stream=stream,
            ring_buffer=ring_buffer,
            detector=mock_detector,
            on_wake_detected=acc.accept_wake_event,
            on_chunk=acc.process_chunk,
            pre_roll_samples=1024,
        )

        try:
            worker.start()

            # 1. Feed frame 0 (silent)
            stream.deliver_raw_frame(np.zeros(512, dtype=np.float32), frames=512)
            time.sleep(0.02)
            self.assertEqual(acc.state, CaptureState.IDLE)

            # 2. Trigger wake detection on frame 1
            mock_detector.process_samples.return_value = WakeDetectionResult(
                detected=True, keyword="MAYA", timestamp=time.time(), sample_count=512
            )
            stream.deliver_raw_frame(np.zeros(512, dtype=np.float32), frames=512)
            time.sleep(0.05)

            # Accumulator received wake event and transitioned to AWAITING_SPEECH
            self.assertEqual(acc.state, CaptureState.AWAITING_SPEECH)

            # 3. Deliver speech chunk (frame 2)
            mock_detector.process_samples.return_value = WakeDetectionResult(
                detected=False, keyword="", timestamp=time.time(), sample_count=512
            )
            stream.deliver_raw_frame(np.ones(512, dtype=np.float32) * 0.5, frames=512)
            time.sleep(0.05)
            self.assertEqual(acc.state, CaptureState.CAPTURING_COMMAND)

            # 4. Deliver 2 trailing silence chunks (frames 3 and 4)
            stream.deliver_raw_frame(np.zeros(512, dtype=np.float32), frames=512)
            stream.deliver_raw_frame(np.zeros(512, dtype=np.float32), frames=512)

            # Utterance should be finalized and available
            utt = acc.get_utterance(timeout=0.5)
            self.assertIsNotNone(utt, "CapturedUtterance must be emitted after trailing silence.")
            self.assertEqual(utt.keyword, "MAYA")
            self.assertFalse(utt.is_truncated)
            self.assertEqual(acc.state, CaptureState.IDLE)

        finally:
            worker.stop()
            stream.close()

    def test_16_production_push_to_talk_untouched(self):
        """Verify production Assistant and AudioCapture remain in push-to-talk mode."""
        capture = AudioCapture()
        self.assertFalse(capture.enable_persistent_stream)
        self.assertIsNone(capture.persistent_stream)
        self.assertFalse(ENABLE_PERSISTENT_AUDIO_STREAM)

        mock_stt = MagicMock()
        mock_tts = MagicMock()
        assistant = MayaAssistant(stt_engine=mock_stt, tts_dispatcher=mock_tts)
        self.assertEqual(assistant.state.value, "IDLE")


if __name__ == "__main__":
    unittest.main()
