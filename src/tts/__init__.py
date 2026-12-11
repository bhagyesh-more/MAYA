"""MAYA Text-to-Speech (TTS) Package.

Exports:
- BaseTTS: Abstract base class
- TTSResult: Standardized synthesis output
- AzureTTSEngine: Microsoft Azure Speech Ava engine
- PiperTTSEngine: Local Piper ONNX engine (English & Hindi)
- WindowsTTSEngine: Local Windows SAPI engine
- HybridTTSDispatcher: Central hybrid router and fallback manager
"""

from src.tts.azure_engine import AzureTTSEngine
from src.tts.base import BaseTTS, TTSResult
from src.tts.dispatcher import HybridTTSDispatcher
from src.tts.offline_engine import PiperTTSEngine, WindowsTTSEngine

__all__ = [
    "BaseTTS",
    "TTSResult",
    "AzureTTSEngine",
    "PiperTTSEngine",
    "WindowsTTSEngine",
    "HybridTTSDispatcher",
]
