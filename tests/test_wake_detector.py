"""Automated Unit & Offline Integration Tests for WakeDetector Wrapper.

Tests cover:
1. Importing and constructing WakeDetector does NOT load the model or open hardware.
2. Configuration validation identifies missing files without attempting downloads.
3. Initialization succeeds with dependency-injected mock spotter.
4. Calling process_samples() before initialize() raises RuntimeError.
5. Invalid audio shapes (empty, multichannel > 1, 3D) raise ValueError.
6. Valid audio chunks are forwarded to spotter; empty detections represented cleanly.
7. Keyword detections are captured and trigger deterministic stream reset.
8. No duplicate detection events fired on subsequent frames.
9. Explicit reset() forwards cleanly to underlying spotter stream.
10. close() and reset() are idempotent and safe when repeated.
11. Underlying spotter exceptions are handled predictably.
12. Production assistant and push-to-talk interfaces remain 100% intact.
13. Optional offline smoke test with real local model & reference WAV (zero hardware).

Author: Senior Python Audio-Systems Engineer
Milestone: Milestone 3
"""

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock
import numpy as np
import scipy.io.wavfile as wav

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.capture import AudioCapture
from src.audio.wake_detector import (
    DEFAULT_KEYWORDS_PATH,
    DEFAULT_MODEL_DIR,
    WakeDetectionResult,
    WakeDetector,
    WakeDetectorConfig,
)
from src.core.assistant import MayaAssistant


class TestWakeDetector(unittest.TestCase):
    """Test suite for WakeDetector wrapper using mocks and offline synthetic frames."""

    def setUp(self):
        self.mock_spotter = MagicMock()
        self.mock_stream = MagicMock()
        self.mock_spotter.create_stream.return_value = self.mock_stream
        self.mock_spotter.is_ready.return_value = False
        self.mock_spotter.get_result.return_value = ""

        self.mock_factory = MagicMock(return_value=self.mock_spotter)
        self.config = WakeDetectorConfig(num_threads=1)
        self.detector = WakeDetector(config=self.config, spotter_factory=self.mock_factory)

    def tearDown(self):
        self.detector.close()

    def test_01_import_and_construction_does_not_load_model_or_access_hardware(self):
        """Verify construction is completely passive (no model loading, zero hardware)."""
        detector = WakeDetector()
        self.assertFalse(detector.is_initialized)
        self.assertEqual(detector.detection_count, 0)
        self.assertEqual(detector.total_samples_fed, 0)
        self.assertEqual(detector.configured_threads, 1)
        detector.close()

    def test_02_config_validation_detects_missing_model_files(self):
        """Verify missing model files raise FileNotFoundError without attempting downloads."""
        bogus_dir = Path("D:/nonexistent_model_dir_12345")
        config = WakeDetectorConfig(model_dir=bogus_dir)
        with self.assertRaises(FileNotFoundError):
            config.validate_files()

    def test_03_mock_spotter_initialization_and_configuration(self):
        """Verify explicit initialize() loads spotter and creates stream."""
        self.detector.initialize()
        self.assertTrue(self.detector.is_initialized)
        self.mock_factory.assert_called_once_with(self.config)
        self.mock_spotter.create_stream.assert_called_once()

        # Idempotent initialize
        self.detector.initialize()
        self.assertEqual(self.mock_factory.call_count, 1)

    def test_04_process_samples_requires_initialization(self):
        """Verify process_samples raises RuntimeError if called prior to initialize()."""
        uninit_detector = WakeDetector(config=self.config, spotter_factory=self.mock_factory)
        samples = np.zeros(512, dtype=np.float32)
        with self.assertRaises(RuntimeError):
            uninit_detector.process_samples(samples)

    def test_05_invalid_audio_input_rejected(self):
        """Verify invalid shapes, dimensions, and empty arrays raise ValueError."""
        self.detector.initialize()

        # Empty array
        with self.assertRaises(ValueError):
            self.detector.process_samples(np.array([], dtype=np.float32))

        # Multichannel array (> 1 channel)
        with self.assertRaises(ValueError):
            self.detector.process_samples(np.zeros((512, 2), dtype=np.float32))

        # 3D array
        with self.assertRaises(ValueError):
            self.detector.process_samples(np.zeros((1, 512, 1), dtype=np.float32))

    def test_06_valid_audio_forwarded_and_no_detection_result(self):
        """Verify valid 1D float32 chunks are accepted and return negative detection."""
        self.detector.initialize()
        samples = np.ones(512, dtype=np.float32) * 0.1

        res = self.detector.process_samples(samples)
        self.assertIsInstance(res, WakeDetectionResult)
        self.assertFalse(res.detected)
        self.assertEqual(res.keyword, "")
        self.assertEqual(res.sample_count, 512)
        self.mock_stream.accept_waveform.assert_called_once()
        self.assertEqual(self.detector.total_samples_fed, 512)
        self.assertEqual(self.detector.detection_count, 0)

    def test_07_detection_reported_and_auto_reset(self):
        """Verify detected keyword is reported and stream is reset immediately."""
        self.detector.initialize()
        # Simulate spotter finding keyword
        self.mock_spotter.is_ready.side_effect = [True, False]
        self.mock_spotter.get_result.return_value = "MAYA"

        samples = np.ones(512, dtype=np.float32)
        res = self.detector.process_samples(samples)

        self.assertTrue(res.detected)
        self.assertEqual(res.keyword, "MAYA")
        self.assertEqual(self.detector.detection_count, 1)
        # Verify automatic reset was invoked to prevent duplicate triggers
        self.mock_spotter.reset_stream.assert_called_once_with(self.mock_stream)

    def test_08_no_duplicate_detections_after_reset(self):
        """Verify that after keyword detection, subsequent frames return clean negative result."""
        self.detector.initialize()
        # Frame 1: Triggers MAYA
        self.mock_spotter.is_ready.side_effect = [True, False]
        self.mock_spotter.get_result.return_value = "MAYA"
        res1 = self.detector.process_samples(np.ones(512, dtype=np.float32))
        self.assertTrue(res1.detected)

        # Frame 2: Stream was reset; returns no keyword
        self.mock_spotter.is_ready.side_effect = [False]
        self.mock_spotter.get_result.return_value = ""
        res2 = self.detector.process_samples(np.ones(512, dtype=np.float32))
        self.assertFalse(res2.detected)
        self.assertEqual(res2.keyword, "")
        self.assertEqual(self.detector.detection_count, 1)

    def test_09_explicit_reset_forwards_to_stream(self):
        """Verify detector.reset() forwards to spotter.reset_stream()."""
        self.detector.initialize()
        self.detector.reset()
        self.mock_spotter.reset_stream.assert_called_once_with(self.mock_stream)

    def test_10_close_is_idempotent_and_releases_resources(self):
        """Verify close() releases spotter and stream handles cleanly."""
        self.detector.initialize()
        self.assertTrue(self.detector.is_initialized)

        self.detector.close()
        self.assertFalse(self.detector.is_initialized)

        # Idempotent close
        self.detector.close()
        self.assertFalse(self.detector.is_initialized)

        # Reset on closed detector does not raise
        self.detector.reset()

    def test_11_underlying_spotter_exception_handled_predictably(self):
        """Verify unhandled spotter errors are logged and raise RuntimeError."""
        self.detector.initialize()
        self.mock_spotter.is_ready.side_effect = RuntimeError("Simulated CFFI crash")

        with self.assertRaises(RuntimeError) as ctx:
            self.detector.process_samples(np.ones(512, dtype=np.float32))
        self.assertIn("Keyword spotter inference exception", str(ctx.exception))

    def test_12_production_push_to_talk_unmodified(self):
        """Verify MayaAssistant and AudioCapture retain default push-to-talk behavior."""
        capture = AudioCapture()
        self.assertFalse(capture.enable_persistent_stream)
        self.assertIsNone(capture.persistent_stream)

        # MayaAssistant default instantiation unaffected
        mock_stt = MagicMock()
        mock_tts = MagicMock()
        assistant = MayaAssistant(stt_engine=mock_stt, tts_dispatcher=mock_tts)
        self.assertEqual(assistant.state.value, "IDLE")


class TestWakeDetectorRealModelOffline(unittest.TestCase):
    """Offline integration test using real local model files (Zero hardware / Zero network)."""

    @unittest.skipUnless(
        DEFAULT_MODEL_DIR.is_dir() and DEFAULT_KEYWORDS_PATH.is_file(),
        "Local Sherpa-ONNX model files not found on disk; skipping offline integration test.",
    )
    def test_13_real_local_model_offline_smoke_test(self):
        """Verify real local model loads, feeds audio, and detects 'MAYA' on reference WAV."""
        ref_wav_path = PROJECT_ROOT / "tests" / "samples" / "en_sample_sapi.wav"
        if not ref_wav_path.is_file():
            self.skipTest("Reference audio en_sample_sapi.wav not found.")

        # Read reference WAV (Zero hardware)
        sr, audio = wav.read(str(ref_wav_path))
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32) / 32768.0
        else:
            audio_float = audio.astype(np.float32)

        # Instantiate real WakeDetector with num_threads=1
        config = WakeDetectorConfig(
            model_dir=DEFAULT_MODEL_DIR,
            keywords_file=DEFAULT_KEYWORDS_PATH,
            sample_rate=sr,
            num_threads=1,
            keywords_score=1.0,
            keywords_threshold=0.25,
        )
        detector = WakeDetector(config=config)
        try:
            detector.initialize()
            self.assertTrue(detector.is_initialized)

            # Feed audio in chunks of 512
            chunk_size = 512
            detections = []
            for i in range(0, len(audio_float), chunk_size):
                chunk = audio_float[i : i + chunk_size]
                if len(chunk) < chunk_size:
                    # Pad tail chunk with zeros
                    chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
                res = detector.process_samples(chunk)
                if res.detected:
                    detections.append(res.keyword)

            # Verify that 'MAYA' was successfully detected in reference WAV
            self.assertIn("MAYA", detections, f"Real model detection failed; got: {detections}")
            self.assertGreaterEqual(detector.detection_count, 1)

        finally:
            detector.close()


if __name__ == "__main__":
    unittest.main()
