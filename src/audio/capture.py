"""Microphone Audio Capture with Voice Activity and Silence Detection for MAYA.

Captures mono float32 PCM at 16,000 Hz (Whisper format).
Implements energy-based voice activity detection (VAD) with adaptive noise calibration
to detect speech onset and conclusion without external neural frameworks.
"""

import logging
from pathlib import Path
import time
from typing import Optional, TYPE_CHECKING
import numpy as np
import sounddevice as sd

from config.settings import AUDIO_SAMPLE_RATE, ENABLE_PERSISTENT_AUDIO_STREAM

if TYPE_CHECKING:
    from src.audio.persistent_stream import PersistentAudioStream

logger = logging.getLogger("MAYA.AudioCapture")


class AudioCapture:
    """Microphone audio capture manager with adaptive silence detection."""

    def __init__(
        self,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        device_id: Optional[int] = None,
        chunk_duration_ms: int = 50,
        enable_persistent_stream: bool = ENABLE_PERSISTENT_AUDIO_STREAM,
        persistent_stream: Optional["PersistentAudioStream"] = None,
    ):
        self.sample_rate = sample_rate
        self.device_id = device_id
        self.chunk_size = int(self.sample_rate * (chunk_duration_ms / 1000.0))
        self._is_capturing = False
        self.enable_persistent_stream = enable_persistent_stream
        self._persistent_stream = persistent_stream

    @property
    def persistent_stream(self) -> Optional["PersistentAudioStream"]:
        """Returns the attached persistent audio stream if enabled."""
        return self._persistent_stream if self.enable_persistent_stream else None

    @property
    def is_capturing(self) -> bool:
        """Returns True if the microphone stream is currently recording."""
        return self._is_capturing

    def record_fixed_duration(self, duration: float = 3.0) -> np.ndarray:
        """Records a fixed duration of audio synchronously.

        Args:
            duration: Recording duration in seconds.

        Returns:
            1D float32 numpy array normalized between -1.0 and 1.0.
        """
        self._is_capturing = True
        try:
            samples = int(duration * self.sample_rate)
            data = sd.rec(
                samples,
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=self.device_id,
            )
            sd.wait()
            return data.flatten()
        finally:
            self._is_capturing = False

    def record_speech_with_vad(
        self,
        max_duration: float = 8.0,
        silence_duration: float = 1.2,
        min_speech_duration: float = 0.4,
        speech_threshold_multiplier: float = 2.2,
        min_energy_threshold: float = 0.005,
    ) -> np.ndarray:
        """Listens on the microphone and captures speech until silence is detected.

        Args:
            max_duration: Maximum recording time in seconds.
            silence_duration: Continuous silence duration in seconds to trigger end-of-speech.
            min_speech_duration: Minimum duration of detected speech before silence can trigger.
            speech_threshold_multiplier: Multiplier over background noise floor to detect speech.
            min_energy_threshold: Absolute minimum RMS floor to count as active speech.

        Returns:
            1D float32 numpy array of speech, or an empty array if only silence was captured.
        """
        self._is_capturing = True
        recorded_chunks: list[np.ndarray] = []

        try:
            # 1. Calibrate background noise floor across first 200ms
            calibration_chunks = max(4, int(0.2 / (self.chunk_size / self.sample_rate)))
            noise_levels = []

            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_size,
                device=self.device_id,
            ) as stream:
                for _ in range(calibration_chunks):
                    chunk, _ = stream.read(self.chunk_size)
                    rms = float(np.sqrt(np.mean(chunk**2)))
                    noise_levels.append(rms)

                ambient_noise = max(0.001, float(np.mean(noise_levels)))
                speech_threshold = max(
                    ambient_noise * speech_threshold_multiplier,
                    min_energy_threshold,
                )
                logger.debug(
                    f"Calibrated noise: {ambient_noise:.5f}, speech threshold: {speech_threshold:.5f}"
                )

                speech_started = False
                silence_start_time: Optional[float] = None
                speech_start_time: Optional[float] = None
                start_loop_time = time.perf_counter()

                while (time.perf_counter() - start_loop_time) < max_duration:
                    chunk, _ = stream.read(self.chunk_size)
                    chunk_flat = chunk.flatten()
                    recorded_chunks.append(chunk_flat)

                    rms = float(np.sqrt(np.mean(chunk_flat**2)))

                    if rms > speech_threshold:
                        if not speech_started:
                            speech_started = True
                            speech_start_time = time.perf_counter()
                            logger.debug("Speech onset detected.")
                        silence_start_time = None
                    else:
                        if speech_started:
                            if silence_start_time is None:
                                silence_start_time = time.perf_counter()
                            else:
                                elapsed_silence = time.perf_counter() - silence_start_time
                                elapsed_speech = time.perf_counter() - (speech_start_time or 0)
                                if (
                                    elapsed_silence >= silence_duration
                                    and elapsed_speech >= min_speech_duration
                                ):
                                    logger.debug("End of speech detected via silence window.")
                                    break

            if not recorded_chunks or not speech_started:
                return np.array([], dtype=np.float32)

            audio_data = np.concatenate(recorded_chunks)
            return audio_data

        except Exception as e:
            logger.error(f"Error during audio capture: {e}")
            return np.array([], dtype=np.float32)
        finally:
            self._is_capturing = False
