"""Interruptible Audio Player for MAYA.

Provides non-blocking audio playback with thread-safe cancellation and barge-in support.
Uses PortAudio via sounddevice.
"""

import logging
from pathlib import Path
import threading
import time
from typing import Optional, Union
import numpy as np
import sounddevice as sd

logger = logging.getLogger("MAYA.AudioPlayer")


class AudioPlayer:
    """Thread-safe, interruptible audio output engine."""

    def __init__(self, default_device: Optional[int] = None):
        self.default_device = default_device
        self._current_stream: Optional[sd.OutputStream] = None
        self._stop_event = threading.Event()
        self._is_playing = False
        self._lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        """Returns True if audio is actively playing."""
        return self._is_playing

    def stop(self):
        """Immediately stops any ongoing playback (barge-in interruption)."""
        with self._lock:
            self._stop_event.set()
            if self._current_stream is not None:
                try:
                    self._current_stream.stop()
                    self._current_stream.close()
                except Exception as e:
                    logger.debug(f"Stream stop exception (expected on cancel): {e}")
                self._current_stream = None
            self._is_playing = False

    def play(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 22050,
        device_id: Optional[int] = None,
        block: bool = True,
    ) -> bool:
        """Plays PCM audio data through sounddevice.

        Args:
            audio_data: 1D numpy array of int16 or float32 PCM audio samples.
            sample_rate: Audio sampling frequency in Hz.
            device_id: Optional target output device ID (None = system default).
            block: If True, waits until playback finishes or is cancelled.

        Returns:
            True if playback completed fully, False if interrupted or failed.
        """
        if len(audio_data) == 0:
            return False

        # Stop any previous playback
        self.stop()
        self._stop_event.clear()

        # Convert to float32 for sounddevice if needed
        if audio_data.dtype == np.int16:
            play_data = audio_data.astype(np.float32) / 32768.0
        else:
            play_data = audio_data.astype(np.float32)

        target_dev = device_id if device_id is not None else self.default_device

        def _playback_worker() -> bool:
            try:
                with self._lock:
                    self._is_playing = True
                    # Open raw output stream
                    stream = sd.OutputStream(
                        samplerate=sample_rate,
                        channels=1 if play_data.ndim == 1 else play_data.shape[1],
                        dtype="float32",
                        device=target_dev,
                    )
                    self._current_stream = stream
                    stream.start()

                chunk_size = 2048
                total_samples = len(play_data)
                curr_idx = 0

                while curr_idx < total_samples:
                    if self._stop_event.is_set():
                        return False

                    end_idx = min(curr_idx + chunk_size, total_samples)
                    chunk = play_data[curr_idx:end_idx]

                    # If stream was aborted from another thread
                    if stream.closed:
                        return False

                    stream.write(chunk)
                    curr_idx = end_idx

                # Drain remaining buffer
                time.sleep(0.05)
                return True

            except Exception as e:
                if self._stop_event.is_set():
                    logger.debug(f"Playback terminated intentionally: {e}")
                else:
                    logger.error(f"Playback error: {e}")
                return False
            finally:
                with self._lock:
                    if self._current_stream is not None:
                        try:
                            self._current_stream.stop()
                            self._current_stream.close()
                        except Exception:
                            pass
                        self._current_stream = None
                    self._is_playing = False

        if block:
            return _playback_worker()
        else:
            thread = threading.Thread(target=_playback_worker, daemon=True)
            thread.start()
            return True
