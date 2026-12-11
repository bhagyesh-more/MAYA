"""MAYA Base Text-to-Speech (TTS) Protocol and Result Data Structures."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np


@dataclass
class TTSResult:
    """Standardized result returned by any TTS provider."""
    audio_data: np.ndarray  # int16 or float32 PCM array
    sample_rate: int
    duration_seconds: float
    inference_time_seconds: float
    real_time_factor: float
    provider: str
    voice_id: str
    language: str
    success: bool = True
    error_message: Optional[str] = None
    metadata: dict = field(default_factory=dict)


class BaseTTS(ABC):
    """Abstract interface that all MAYA TTS providers must implement."""

    @abstractmethod
    def is_available(self, language: str = "en") -> bool:
        """Checks if the provider is currently available for the requested language."""
        pass

    @abstractmethod
    def supported_languages(self) -> list[str]:
        """Returns the list of ISO language codes supported by this provider."""
        pass

    @abstractmethod
    def synthesize(self, text: str, language: str = "en") -> TTSResult:
        """Synthesizes text into audio data.

        Args:
            text: Input string to synthesize.
            language: Target ISO language code ('en', 'hi', 'mr').

        Returns:
            TTSResult containing the synthesized PCM audio array and timing metrics.
        """
        pass
