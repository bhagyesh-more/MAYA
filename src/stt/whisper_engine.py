"""MAYA Local Speech-to-Text Engine using faster-whisper.

Runs 100% locally on CPU using CTranslate2 with int8 quantization.
Supports multilingual transcription and language detection for English, Hindi, and Marathi.
"""

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Union
import numpy as np

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

from config.settings import CT2_DIR, WHISPER_MODEL, WHISPER_COMPUTE_TYPE, WHISPER_CPU_THREADS

DEFAULT_INITIAL_PROMPT: str = "MAYA personal assistant. English, हिन्दी, मराठी."

# Sentinel to distinguish an omitted prompt argument from explicit None (prompt disabled)
_PROMPT_UNSET: object = object()


@dataclass
class TranscriptionResult:
    """Structured result returned by the STT engine."""
    text: str
    language: str
    language_probability: float
    duration_seconds: float
    inference_time_seconds: float
    real_time_factor: float
    segments: list[dict[str, Any]] = field(default_factory=list)


class WhisperEngine:
    """High-performance local STT wrapper using faster-whisper on CPU."""

    def __init__(
        self,
        model_size: str | None = None,
        device: str = "cpu",
        compute_type: str | None = None,
        cpu_threads: int | None = None,
        download_root: str | Path | None = None,
        default_initial_prompt: str | None = None,
        local_files_only: bool = True,
    ):
        if WhisperModel is None:
            raise ImportError(
                "faster-whisper is not installed. Please install it in the virtual environment."
            )

        self.model_size = model_size or WHISPER_MODEL
        self.device = device
        self.compute_type = compute_type or WHISPER_COMPUTE_TYPE
        self.cpu_threads = cpu_threads or WHISPER_CPU_THREADS
        self.download_root = Path(download_root) if download_root else CT2_DIR
        self.default_initial_prompt = default_initial_prompt
        self.local_files_only = local_files_only

        # Ensure download directory on Drive D: exists
        self.download_root.mkdir(parents=True, exist_ok=True)

        self._model: WhisperModel | None = None
        self._load_duration_seconds: float = 0.0

    @property
    def is_loaded(self) -> bool:
        """Returns True if the underlying model is loaded in memory."""
        return self._model is not None

    @property
    def load_duration_seconds(self) -> float:
        """Returns the time taken to load the model."""
        return self._load_duration_seconds

    def load_model(self, local_files_only: bool | None = None) -> float:
        """Loads the model into memory and returns the load time in seconds.

        If the model weights are not found in download_root, faster-whisper
        downloads them into that folder directly unless local_files_only is True.
        """
        if self._model is not None:
            return self._load_duration_seconds

        lfo = self.local_files_only if local_files_only is None else local_files_only

        start_time = time.perf_counter()
        self._model = WhisperModel(
            model_size_or_path=self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
            download_root=str(self.download_root),
            local_files_only=lfo,
        )
        self._load_duration_seconds = time.perf_counter() - start_time
        return self._load_duration_seconds

    def transcribe(
        self,
        audio: Union[str, Path, np.ndarray],
        language: str | None = None,
        beam_size: int = 5,
        initial_prompt: Union[str, None, object] = _PROMPT_UNSET,
        vad_filter: bool = False,
    ) -> TranscriptionResult:
        """Transcribes an audio file or float32 mono numpy array.

        Args:
            audio: Path to audio file or 1D numpy array of float32 samples (-1.0 to 1.0).
            language: Language code ('en', 'hi', 'mr') or None for automatic detection.
            beam_size: Beam search width (default: 5).
            initial_prompt: Optional prompt to bias vocabulary/script (e.g., 'English, हिन्दी, मराठी.').
                If omitted, uses configured default_initial_prompt.
                If string, uses that string.
                If None, explicitly disables prompt-biasing for this call.
            vad_filter: Whether to apply Silero VAD to filter out non-speech segments.

        Returns:
            TranscriptionResult with text, language, timing, and segment details.
        """
        if not self.is_loaded:
            self.load_model()

        audio_input: Union[str, np.ndarray]
        if isinstance(audio, Path):
            audio_input = str(audio)
        elif isinstance(audio, np.ndarray):
            # Ensure float32 1D array
            if audio.ndim > 1:
                audio = audio.flatten()
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            # Normalize if integer data was passed
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / 32768.0
            audio_input = audio
        else:
            audio_input = str(audio)

        prompt_to_use = self.default_initial_prompt if initial_prompt is _PROMPT_UNSET else initial_prompt

        start_infer = time.perf_counter()
        segments_gen, info = self._model.transcribe(
            audio=audio_input,
            language=language,
            beam_size=beam_size,
            initial_prompt=prompt_to_use,
            vad_filter=vad_filter,
        )

        segment_list = []
        collected_text = []

        for seg in segments_gen:
            collected_text.append(seg.text)
            segment_list.append({
                "id": seg.id,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "avg_logprob": seg.avg_logprob,
                "no_speech_prob": seg.no_speech_prob,
            })

        inference_time = time.perf_counter() - start_infer
        full_text = " ".join("".join(collected_text).split()).strip()
        duration = float(info.duration) if info.duration > 0 else 0.001
        rtf = inference_time / duration if duration > 0 else 0.0

        return TranscriptionResult(
            text=full_text,
            language=info.language,
            language_probability=float(info.language_probability),
            duration_seconds=duration,
            inference_time_seconds=inference_time,
            real_time_factor=rtf,
            segments=segment_list,
        )

    def get_model_storage_info(self) -> dict[str, Any]:
        """Calculates storage occupied by downloaded models in download_root."""
        total_bytes = 0
        file_count = 0
        if self.download_root.exists():
            for p in self.download_root.rglob("*"):
                if p.is_file():
                    total_bytes += p.stat().st_size
                    file_count += 1
        return {
            "download_root": str(self.download_root),
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
            "file_count": file_count,
        }
