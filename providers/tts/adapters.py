"""Cloud-Portable TTS Adapters (Azure, Piper, Browser Web Speech Fallback, and Router)."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import List, Optional
import wave

from providers.tts.base import BaseCloudTTSProvider, TTSAudioResult
from security.secrets.manager import is_configured_secret


def _pcm_int16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class AzureCloudTTSAdapter(BaseCloudTTSProvider):
    """Optional Azure Speech TTS adapter wrapping legacy AzureTTSEngine cleanly."""

    def __init__(
        self,
        subscription_key: str = "",
        region: str = "centralindia",
        voice_name: str = "en-US-Ava:DragonHDLatestNeural",
        enabled: bool = True,
    ):
        self.subscription_key = subscription_key
        self.region = region
        self.voice_name = voice_name
        self.enabled = enabled

    @property
    def provider_name(self) -> str:
        return "azure"

    def is_available(self, language: str = "en") -> bool:
        if not self.enabled or not is_configured_secret(self.subscription_key, min_length=16):
            return False
        try:
            import azure.cognitiveservices.speech  # noqa: F401
        except ImportError:
            return False
        if "DragonHDLatestNeural" in self.voice_name and language != "en":
            return False
        return True

    def supported_languages(self) -> List[str]:
        return ["en", "hi", "mr"] if "Multilingual" in self.voice_name else ["en"]

    async def synthesize(self, text: str, language: str = "en") -> TTSAudioResult:
        if not self.is_available(language):
            return TTSAudioResult(
                audio_bytes=b"",
                mime_type="audio/wav",
                sample_rate=16000,
                provider=self.provider_name,
                voice_id=self.voice_name,
                language=language,
                success=False,
                error_message="Azure TTS unavailable or unconfigured.",
            )
        from src.tts.azure_engine import AzureTTSEngine

        engine = AzureTTSEngine(
            subscription_key=self.subscription_key,
            region=self.region,
            voice_name=self.voice_name,
        )
        res = await asyncio.to_thread(engine.synthesize, text, language)
        if not res.success:
            return TTSAudioResult(
                audio_bytes=b"",
                mime_type="audio/wav",
                sample_rate=res.sample_rate,
                provider=self.provider_name,
                voice_id=res.voice_id,
                language=language,
                success=False,
                error_message=res.error_message,
            )
        wav_bytes = _pcm_int16_to_wav_bytes(res.audio_data.tobytes(), res.sample_rate)
        return TTSAudioResult(
            audio_bytes=wav_bytes,
            mime_type="audio/wav",
            sample_rate=res.sample_rate,
            provider=self.provider_name,
            voice_id=res.voice_id,
            language=language,
            success=True,
        )


class PiperCloudTTSAdapter(BaseCloudTTSProvider):
    """Optional Linux-portable Piper ONNX adapter wrapping legacy PiperTTSEngine."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir

    @property
    def provider_name(self) -> str:
        return "piper"

    def _build_engine(self):
        from src.tts.offline_engine import PiperTTSEngine
        return PiperTTSEngine(cache_dir=self.cache_dir)

    def is_available(self, language: str = "en") -> bool:
        try:
            return self._build_engine().is_available(language)
        except Exception:
            return False

    def supported_languages(self) -> List[str]:
        try:
            return self._build_engine().supported_languages()
        except Exception:
            return []

    async def synthesize(self, text: str, language: str = "en") -> TTSAudioResult:
        try:
            engine = self._build_engine()
            res = await asyncio.to_thread(engine.synthesize, text, language)
            if not res.success:
                return TTSAudioResult(
                    audio_bytes=b"",
                    mime_type="audio/wav",
                    sample_rate=res.sample_rate,
                    provider=self.provider_name,
                    voice_id=res.voice_id,
                    language=language,
                    success=False,
                    error_message=res.error_message,
                )
            wav_bytes = _pcm_int16_to_wav_bytes(res.audio_data.tobytes(), res.sample_rate)
            return TTSAudioResult(
                audio_bytes=wav_bytes,
                mime_type="audio/wav",
                sample_rate=res.sample_rate,
                provider=self.provider_name,
                voice_id=res.voice_id,
                language=language,
                success=True,
            )
        except Exception as exc:
            return TTSAudioResult(
                audio_bytes=b"",
                mime_type="audio/wav",
                sample_rate=22050,
                provider=self.provider_name,
                voice_id="piper",
                language=language,
                success=False,
                error_message=str(exc),
            )


class BrowserSpeechFallbackProvider(BaseCloudTTSProvider):
    """Zero-cost fallback signaling the PWA client to synthesize via Web Speech API."""

    @property
    def provider_name(self) -> str:
        return "browser_speech"

    def is_available(self, language: str = "en") -> bool:
        return language in ("en", "hi", "mr")

    def supported_languages(self) -> List[str]:
        return ["en", "hi", "mr"]

    async def synthesize(self, text: str, language: str = "en") -> TTSAudioResult:
        return TTSAudioResult(
            audio_bytes=b"",
            mime_type="application/json",
            sample_rate=0,
            provider=self.provider_name,
            voice_id="web-speech-api",
            language=language,
            success=True,
            use_browser_speech=True,
            metadata={"spoken_text": text, "lang_tag": {"en": "en-US", "hi": "hi-IN", "mr": "mr-IN"}.get(language, "en-US")},
        )


class TTSRouter:
    """Routes TTS synthesis across cloud/neural engines with browser-speech fallback."""

    def __init__(self, providers: Optional[List[BaseCloudTTSProvider]] = None):
        self._providers: List[BaseCloudTTSProvider] = providers or [BrowserSpeechFallbackProvider()]

    def list_available(self) -> List[dict]:
        return [
            {
                "provider": p.provider_name,
                "supported_languages": p.supported_languages(),
                "available_en": p.is_available("en"),
            }
            for p in self._providers
        ]

    async def synthesize(self, text: str, language: str = "en") -> TTSAudioResult:
        for p in self._providers:
            if not p.is_available(language):
                continue
            res = await p.synthesize(text, language=language)
            if res.success:
                return res
        return await BrowserSpeechFallbackProvider().synthesize(text, language=language)
