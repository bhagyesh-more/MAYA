"""Cloud, Optional Local Whisper, and Mock STT Adapters."""

from __future__ import annotations

import asyncio
import io
from typing import List, Optional
import wave

import httpx

from providers.stt.base import BaseSTTProvider, STTResult
from security.secrets.manager import is_configured_secret, redact_secrets


class OpenAICompatibleSTTProvider(BaseSTTProvider):
    """Cloud STT adapter for Groq Whisper or OpenAI Whisper REST APIs."""

    def __init__(
        self,
        provider_id: str = "groq_whisper",
        endpoint_url: str = "https://api.groq.com/openai/v1/audio/transcriptions",
        api_key: str = "",
        model: str = "whisper-large-v3-turbo",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self._provider_id = provider_id
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.model = model
        self._transport = transport

    @property
    def provider_name(self) -> str:
        return self._provider_id

    def is_available(self) -> bool:
        return is_configured_secret(self.api_key, min_length=12)

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        language: Optional[str] = "en",
    ) -> STTResult:
        if not self.is_available():
            return STTResult(
                text="",
                language=language or "en",
                provider=self.provider_name,
                success=False,
                error_message="Cloud STT provider is not configured.",
            )
        if not audio_bytes:
            return STTResult(
                text="",
                language=language or "en",
                provider=self.provider_name,
                success=False,
                error_message="Empty audio payload.",
            )

        ext = "webm" if "webm" in mime_type else "wav"
        files = {"file": (f"audio.{ext}", audio_bytes, mime_type)}
        data = {"model": self.model}
        if language and language != "auto":
            data["language"] = language

        try:
            async with httpx.AsyncClient(timeout=25.0, transport=self._transport) as client:
                resp = await client.post(
                    self.endpoint_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=data,
                    files=files,
                )
            if resp.status_code != 200:
                return STTResult(
                    text="",
                    language=language or "en",
                    provider=self.provider_name,
                    success=False,
                    error_message=f"STT HTTP {resp.status_code}: {redact_secrets(resp.text[:200], (self.api_key,))}",
                )
            payload = resp.json()
            return STTResult(
                text=(payload.get("text") or "").strip(),
                language=payload.get("language") or language or "en",
                provider=self.provider_name,
                success=True,
            )
        except Exception as exc:
            return STTResult(
                text="",
                language=language or "en",
                provider=self.provider_name,
                success=False,
                error_message=redact_secrets(str(exc), (self.api_key,)),
            )


class LocalWhisperSTTAdapter(BaseSTTProvider):
    """Lazy optional adapter wrapping legacy src.stt.whisper_engine.WhisperEngine."""

    def __init__(self):
        self._engine = None

    @property
    def provider_name(self) -> str:
        return "local_whisper"

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        language: Optional[str] = "en",
    ) -> STTResult:
        if not self.is_available():
            return STTResult(
                text="",
                language=language or "en",
                provider=self.provider_name,
                success=False,
                error_message="faster-whisper is not installed on this runtime.",
            )
        import numpy as np
        from src.stt.whisper_engine import WhisperEngine

        if self._engine is None:
            self._engine = WhisperEngine()

        def _run() -> STTResult:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            lang_arg = None if (language == "auto") else language
            res = self._engine.transcribe(pcm, language=lang_arg, vad_filter=True)
            return STTResult(
                text=res.text,
                language=res.language,
                confidence=res.language_probability,
                provider=self.provider_name,
                duration_seconds=res.duration_seconds,
                success=True,
            )

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            return STTResult(
                text="",
                language=language or "en",
                provider=self.provider_name,
                success=False,
                error_message=f"Local Whisper transcription error: {exc}",
            )


class MockSTTProvider(BaseSTTProvider):
    """Deterministic STT provider for automated pipeline tests."""

    def __init__(self, canned_text: str = "What time is it?", language: str = "en", available: bool = True):
        self.canned_text = canned_text
        self.language = language
        self._available = available

    @property
    def provider_name(self) -> str:
        return "mock_stt"

    def is_available(self) -> bool:
        return self._available

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        language: Optional[str] = "en",
    ) -> STTResult:
        if not audio_bytes:
            return STTResult(text="", language=language or self.language, provider=self.provider_name, success=False, error_message="Empty audio.")
        return STTResult(
            text=self.canned_text,
            language=language if (language and language != "auto") else self.language,
            confidence=0.99,
            provider=self.provider_name,
            success=True,
        )


class STTRouter:
    """Selects best available STT provider with graceful fallback."""

    def __init__(self, providers: Optional[List[BaseSTTProvider]] = None):
        self._providers: List[BaseSTTProvider] = providers or []

    def available_providers(self) -> List[str]:
        return [p.provider_name for p in self._providers if p.is_available()]

    async def transcribe(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        language: Optional[str] = "en",
    ) -> STTResult:
        for p in self._providers:
            if not p.is_available():
                continue
            res = await p.transcribe_audio(audio_bytes, mime_type=mime_type, language=language)
            if res.success:
                return res
        return STTResult(
            text="",
            language=language or "en",
            provider="browser_speech_fallback",
            success=False,
            error_message="No server-side STT provider available; use browser Web Speech API or text fallback.",
        )
