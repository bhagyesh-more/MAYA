"""Speech-to-text components (faster-whisper)."""

from src.stt.whisper_engine import (
    DEFAULT_INITIAL_PROMPT,
    TranscriptionResult,
    WhisperEngine,
    _PROMPT_UNSET,
)

__all__ = ["DEFAULT_INITIAL_PROMPT", "TranscriptionResult", "WhisperEngine", "_PROMPT_UNSET"]


