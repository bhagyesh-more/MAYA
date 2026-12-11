"""MAYA STT Providers Package."""

from providers.stt.adapters import (
    LocalWhisperSTTAdapter,
    MockSTTProvider,
    OpenAICompatibleSTTProvider,
    STTRouter,
)
from providers.stt.base import BaseSTTProvider, STTResult

__all__ = [
    "BaseSTTProvider",
    "LocalWhisperSTTAdapter",
    "MockSTTProvider",
    "OpenAICompatibleSTTProvider",
    "STTResult",
    "STTRouter",
]
