"""Provider-Independent Cloud Text-to-Speech (TTS) Abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional


@dataclass
class TTSAudioResult:
    """Cloud-portable TTS result (WAV/PCM bytes or browser-speech directive)."""
    audio_bytes: bytes
    mime_type: str
    sample_rate: int
    provider: str
    voice_id: str
    language: str
    success: bool = True
    use_browser_speech: bool = False
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseCloudTTSProvider(ABC):
    """Abstract async TTS interface."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass

    @abstractmethod
    def is_available(self, language: str = "en") -> bool:
        pass

    @abstractmethod
    def supported_languages(self) -> List[str]:
        pass

    @abstractmethod
    async def synthesize(self, text: str, language: str = "en") -> TTSAudioResult:
        pass

    async def synthesize_stream(self, text: str, language: str = "en", chunk_size: int = 8192) -> AsyncIterator[bytes]:
        res = await self.synthesize(text, language=language)
        if res.success and res.audio_bytes:
            for idx in range(0, len(res.audio_bytes), chunk_size):
                yield res.audio_bytes[idx : idx + chunk_size]
