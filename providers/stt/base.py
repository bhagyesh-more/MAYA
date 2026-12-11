"""Provider-Independent Speech-to-Text (STT) Abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class STTResult:
    """Normalized transcription output across cloud and local STT providers."""
    text: str
    language: str
    confidence: float = 1.0
    provider: str = "unknown"
    duration_seconds: float = 0.0
    success: bool = True
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseSTTProvider(ABC):
    """Abstract async STT interface."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        language: Optional[str] = "en",
    ) -> STTResult:
        pass
