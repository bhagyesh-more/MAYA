"""Automated Synthetic Unit Tests for PersistentAudioStream & Opt-In Integration.

Tests cover:
1. Construction does not open an audio device.
2. Valid mono float32 frames are accepted and queued.
3. 2D mono arrays are squeezed to 1D float32.
4. Stereo 2D arrays are downmixed to mono via arithmetic mean.
5. Non-512 frame lengths are rejected without compressing timeline.
6. Multichannel (>2 ch) and invalid array dimensions are rejected.
7. Bounded queue capacity enforcement and overflow drop accounting.
8. Advance generation purges queue and resets sequence numbers.
9. Stale generation chunks are discarded upon consumption.
10. Driver discontinuity status flags are tracked on chunks and metrics.
11. Stream lifecycle: start, stop, close are idempotent and do not deadlock.
12. read_available_chunks drains queue deterministically.
13. Opt-in flag defaults to disabled in config and AudioCapture.
14. AudioCapture push-to-talk constructor and methods remain 100% compatible.

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 1
"""

from pathlib import Path
import queue
import sys
import unittest
from unittest.mock import MagicMock
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ENABLE_PERSISTENT_AUDIO_STREAM
from src.audio.capture import AudioCapture
from src.audio.persistent_stream import (
    PersistentAudioStream,
    StreamChunk,
    StreamConfig,
    StreamState,
)


class TestPersistentAudioStream(unittest.TestCase):
    """Test suite for PersistentAudioStream abstraction using synthetic frames."""

    def setUp(self):
        self.config = StreamConfig(
            sample_rate=16000,
            chunk_size=512,
            channels=1,
            max_queue_chunks=10,
        )
        self.stream = PersistentAudioStream(config=self.config)

    def tearDown(self):
        self.stream.close()

    def test_01_construction_does_not_open_device(self):
        """Verify stream construction is side-effect free and does not open hardware."""
        mock_factory = MagicMock()
        stream = PersistentAudioStream(config=self.config, stream_factory=mock_factory)
        self.assertEqual(stream.state, StreamState.CREATED)
        self.assertFalse(stream.is_running)
        mock_factory.assert_not_called()
        stream.close()

    def test_02_valid_mono_float32_frames_accepted(self):
        """Verify 1D float32 array of chunk_size is validated and enqueued."""
        frame = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
        success = self.stream.deliver_raw_frame(frame, frames=512)
        self.assertTrue(success)

        chunk = self.stream.read_chunk(timeout=0.1)
        self.assertIsNotNone(chunk)
        self.assertEqual(chunk.generation, 0)
        self.assertEqual(chunk.sequence, 0)
        self.assertEqual(chunk.delivered_frame_start, 0)
        self.assertEqual(chunk.delivered_frame_end, 512)
        self.assertEqual(chunk.data.shape, (512,))
        self.assertEqual(chunk.data.dtype, np.float32)
        self.assertFalse(chunk.data.flags.writeable)
        np.testing.assert_array_almost_equal(chunk.data, frame)

        metrics = self.stream.get_metrics()
        self.assertEqual(metrics.accepted_samples_total, 512)
        self.assertEqual(metrics.callback_delivered_frames_tot, 512)
        self.assertEqual(metrics.malformed_frames_total, 0)

    def test_03_2d_mono_squeezed_and_accepted(self):
        """Verify 2D mono array (512, 1) is squeezed to 1D (512,)."""
        frame_2d = np.ones((512, 1), dtype=np.float32) * 0.25
        success = self.stream.deliver_raw_frame(frame_2d, frames=512)
        self.assertTrue(success)

        chunk = self.stream.read_chunk(timeout=0.1)
        self.assertIsNotNone(chunk)
        self.assertEqual(chunk.data.shape, (512,))
        self.assertEqual(chunk.data.ndim, 1)
        self.assertAlmostEqual(float(chunk.data[0]), 0.25)

    def test_04_stereo_downmixed_via_mean(self):
        """Verify 2D stereo array (512, 2) is downmixed to mono via (L + R) * 0.5."""
        left = np.ones((512, 1), dtype=np.float32) * 0.4
        right = np.ones((512, 1), dtype=np.float32) * 0.8
        stereo = np.hstack([left, right])  # Shape (512, 2)

        success = self.stream.deliver_raw_frame(stereo, frames=512)
        self.assertTrue(success)

        chunk = self.stream.read_chunk(timeout=0.1)
        self.assertIsNotNone(chunk)
        self.assertEqual(chunk.data.shape, (512,))
        # Expected: (0.4 + 0.8) * 0.5 = 0.6
        np.testing.assert_array_almost_equal(chunk.data, np.ones(512, dtype=np.float32) * 0.6)

    def test_05_invalid_frame_length_rejected_and_timeline_preserved(self):
        """Verify non-512 frames are rejected, but cumulative frame clock is NOT compressed."""
        short_frame = np.zeros(256, dtype=np.float32)
        success = self.stream.deliver_raw_frame(short_frame, frames=256)
        self.assertFalse(success)

        metrics = self.stream.get_metrics()
        self.assertEqual(metrics.malformed_frames_total, 256)
        # Crucial timeline invariant: cumulative frames MUST advance by 256
        self.assertEqual(metrics.callback_delivered_frames_tot, 256)
        self.assertEqual(metrics.accepted_samples_total, 0)
        self.assertIsNone(self.stream.read_chunk(timeout=0.0))

    def test_06_invalid_multichannel_rejected(self):
        """Verify arrays with >2 channels (e.g. 5.1 or 4-channel surround) are rejected."""
        multichannel = np.zeros((512, 4), dtype=np.float32)
        success = self.stream.deliver_raw_frame(multichannel, frames=512)
        self.assertFalse(success)

        metrics = self.stream.get_metrics()
        self.assertEqual(metrics.malformed_frames_total, 512)
        self.assertEqual(metrics.callback_delivered_frames_tot, 512)
        self.assertEqual(metrics.accepted_samples_total, 0)

    def test_07_invalid_shape_3d_rejected(self):
        """Verify 3D or higher dimensional arrays are rejected safely."""
        array_3d = np.zeros((1, 512, 1), dtype=np.float32)
        success = self.stream.deliver_raw_frame(array_3d, frames=512)
        self.assertFalse(success)
        self.assertEqual(self.stream.get_metrics().malformed_frames_total, 512)

    def test_08_bounded_queue_capacity_and_overflow_accounting(self):
        """Verify queue bounds are enforced and overflow drops are recorded explicitly."""
        small_config = StreamConfig(chunk_size=512, max_queue_chunks=3)
        bounded_stream = PersistentAudioStream(config=small_config)

        # Deliver 3 chunks to fill queue capacity exactly
        for i in range(3):
            ok = bounded_stream.deliver_raw_frame(np.ones(512, dtype=np.float32) * i, frames=512)
            self.assertTrue(ok)

        # 4th chunk must fail with queue full
        overflow_ok = bounded_stream.deliver_raw_frame(np.ones(512, dtype=np.float32) * 99, frames=512)
        self.assertFalse(overflow_ok)

        metrics = bounded_stream.get_metrics()
        self.assertEqual(metrics.overflow_drop_count, 1)
        self.assertEqual(metrics.queue_dropped_samples_total, 512)
        self.assertEqual(metrics.accepted_samples_total, 1536)
        self.assertEqual(metrics.callback_delivered_frames_tot, 2048)

        # Consume 3 queued chunks and verify sequences 0, 1, 2
        chunks = bounded_stream.read_available_chunks(max_chunks=10)
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.sequence for c in chunks], [0, 1, 2])
        self.assertIsNone(bounded_stream.read_chunk(timeout=0.0))
        bounded_stream.close()

    def test_09_stale_generation_chunks_rejected_on_read(self):
        """Verify advancing generation purges queue and rejects any stale chunks."""
        # Deliver 2 chunks in generation 0
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32), frames=512)
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32), frames=512)

        # Advance generation to 1
        new_gen = self.stream.advance_generation()
        self.assertEqual(new_gen, 1)
        self.assertEqual(self.stream.active_generation, 1)

        # Queue should be purged by advance_generation
        self.assertIsNone(self.stream.read_chunk(timeout=0.0))

        # Deliver a chunk in generation 1
        self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32) * 42, frames=512)
        new_chunk = self.stream.read_chunk(timeout=0.1)
        self.assertIsNotNone(new_chunk)
        self.assertEqual(new_chunk.generation, 1)
        self.assertEqual(new_chunk.sequence, 0)
        self.assertAlmostEqual(float(new_chunk.data[0]), 42.0)

    def test_10_driver_discontinuity_flag_handling(self):
        """Verify PortAudio CallbackFlags overflow is marked on chunk and counted."""
        class MockFlags:
            input_overflow = True
            input_underflow = False

        frame = np.zeros(512, dtype=np.float32)
        ok = self.stream.deliver_raw_frame(frame, frames=512, status_flags=MockFlags())
        self.assertTrue(ok)

        chunk = self.stream.read_chunk(timeout=0.1)
        self.assertIsNotNone(chunk)
        self.assertTrue(chunk.driver_discontinuity)
        self.assertEqual(self.stream.get_metrics().driver_discontinuities_count, 1)

    def test_11_stop_and_close_idempotent_no_deadlock(self):
        """Verify start, stop, and close are idempotent and do not deadlock."""
        mock_hw = MagicMock()
        mock_factory = MagicMock(return_value=mock_hw)
        stream = PersistentAudioStream(config=self.config, stream_factory=mock_factory)

        stream.start()
        self.assertEqual(stream.state, StreamState.RUNNING)
        mock_factory.assert_called_once()
        mock_hw.start.assert_called_once()

        # Idempotent start
        stream.start()
        self.assertEqual(mock_hw.start.call_count, 1)

        # Stop
        stream.stop()
        self.assertEqual(stream.state, StreamState.STOPPED)
        mock_hw.stop.assert_called_once()

        # Idempotent stop
        stream.stop()
        self.assertEqual(mock_hw.stop.call_count, 1)

        # Close
        stream.close()
        self.assertEqual(stream.state, StreamState.CLOSED)
        mock_hw.close.assert_called_once()

        # Idempotent close
        stream.close()
        self.assertEqual(mock_hw.close.call_count, 1)

        # Cannot restart closed stream
        with self.assertRaises(RuntimeError):
            stream.start()

    def test_12_read_available_chunks_drains_correctly(self):
        """Verify read_available_chunks returns multiple items up to limit."""
        for i in range(5):
            self.stream.deliver_raw_frame(np.ones(512, dtype=np.float32) * i, frames=512)

        batch = self.stream.read_available_chunks(max_chunks=3)
        self.assertEqual(len(batch), 3)
        self.assertEqual([c.sequence for c in batch], [0, 1, 2])

        remaining = self.stream.read_available_chunks(max_chunks=10)
        self.assertEqual(len(remaining), 2)
        self.assertEqual([c.sequence for c in remaining], [3, 4])


class TestOptInAndPushToTalkCompatibility(unittest.TestCase):
    """Test suite ensuring push-to-talk default is intact and opt-in flag works."""

    def test_13_opt_in_flag_defaults_to_disabled(self):
        """Verify ENABLE_PERSISTENT_AUDIO_STREAM defaults to False."""
        self.assertFalse(ENABLE_PERSISTENT_AUDIO_STREAM)

        capture = AudioCapture()
        self.assertFalse(capture.enable_persistent_stream)
        self.assertIsNone(capture.persistent_stream)

    def test_14_existing_push_to_talk_api_compatibility(self):
        """Verify AudioCapture constructor and methods preserve exact baseline signatures."""
        capture = AudioCapture(sample_rate=16000, device_id=None, chunk_duration_ms=50)
        self.assertEqual(capture.sample_rate, 16000)
        self.assertIsNone(capture.device_id)
        self.assertEqual(capture.chunk_size, 800)  # 16000 * (50/1000) = 800
        self.assertFalse(capture.is_capturing)

        # Verify method presence and callable
        self.assertTrue(callable(getattr(capture, "record_fixed_duration", None)))
        self.assertTrue(callable(getattr(capture, "record_speech_with_vad", None)))

    def test_15_opt_in_injection_enables_persistent_stream(self):
        """Verify explicit opt-in injection attaches persistent stream without starting hardware."""
        stream = PersistentAudioStream()
        capture = AudioCapture(
            enable_persistent_stream=True,
            persistent_stream=stream,
        )
        self.assertTrue(capture.enable_persistent_stream)
        self.assertIs(capture.persistent_stream, stream)
        self.assertEqual(stream.state, StreamState.CREATED)
        stream.close()


if __name__ == "__main__":
    unittest.main()
