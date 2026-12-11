"""Provider Adapter Tests (LLM, STT, TTS, Retries, Streaming, Fallbacks, Secret Redaction)."""

from __future__ import annotations

import json
import httpx
import pytest

from providers.llm.base import LLMErrorCode, LLMMessage, ToolSpec
from providers.llm.fallback import MockLLMProvider
from providers.llm.gemini import GeminiLLMProvider
from providers.llm.openai_compat import OpenAICompatibleProvider
from providers.llm.registry import LLMRouter
from providers.stt.adapters import MockSTTProvider, OpenAICompatibleSTTProvider, STTRouter
from providers.tts.adapters import BrowserSpeechFallbackProvider, TTSRouter


@pytest.mark.asyncio
async def test_gemini_provider_success_tool_call_and_error_redaction():
    secret = "AIzaTestFakeSecretKey1234567890123456"

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == secret
        assert secret not in str(request.url)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Checking time. "},
                                {"functionCall": {"name": "get_current_datetime", "args": {}}},
                            ]
                        }
                    }
                ],
                "usageMetadata": {"totalTokenCount": 42},
            },
        )

    provider = GeminiLLMProvider(api_key=secret, model="gemini-2.5-flash", transport=httpx.MockTransport(_handler))
    assert secret not in repr(provider)
    resp = await provider.generate(
        [LLMMessage(role="user", content="What time is it?")],
        tools=[ToolSpec(name="get_current_datetime", description="Get time", parameters={"type": "object"})],
    )
    assert resp.success is True
    assert resp.tokens_used == 42
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_current_datetime"

    # Rate limit normalization & secret scrubbing
    def _err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"Upstream failure with {secret}")

    err_provider = GeminiLLMProvider(api_key=secret, transport=httpx.MockTransport(_err_handler))
    err_resp = await err_provider.generate([LLMMessage(role="user", content="Hi")])
    assert err_resp.success is False
    assert err_resp.error_code == LLMErrorCode.PROVIDER_ERROR
    assert secret not in (err_resp.error_message or "")


@pytest.mark.asyncio
async def test_openai_compatible_provider_and_streaming():
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "OpenAI compat response"}}],
                "usage": {"total_tokens": 15},
            },
        )

    provider = OpenAICompatibleProvider(
        provider_id="groq",
        api_key="gsk_test_key_1234567890",
        model="llama-3.3-70b-versatile",
        transport=httpx.MockTransport(_handler),
    )
    resp = await provider.generate([LLMMessage(role="user", content="Hello")])
    assert resp.success and resp.text == "OpenAI compat response"

    chunks = [c.delta async for c in provider.stream([LLMMessage(role="user", content="Hello")]) if c.delta]
    assert "".join(chunks) == "Hello world"


@pytest.mark.asyncio
async def test_llm_router_fallback_and_health_tracking():
    failing = MockLLMProvider(simulate_error="rate limited", error_code=LLMErrorCode.RATE_LIMITED)
    healthy = MockLLMProvider(canned_response="Recovered from backup")
    # Give distinct names via subclassing
    class PrimaryMock(MockLLMProvider):
        @property
        def provider_name(self) -> str:
            return "primary"

    class BackupMock(MockLLMProvider):
        @property
        def provider_name(self) -> str:
            return "backup"

    p1 = PrimaryMock(simulate_error="rate limited", error_code=LLMErrorCode.RATE_LIMITED)
    p2 = BackupMock(canned_response="Recovered via backup")
    router = LLMRouter(providers=[p1, p2], default_provider="primary", max_retries=1, retry_backoff_seconds=0.01)

    resp = await router.generate([LLMMessage(role="user", content="Hello")])
    assert resp.success and resp.provider == "backup"
    assert resp.text == "Recovered via backup"
    health_map = {h.provider: h for h in router.list_providers()}
    assert health_map["primary"].total_failures == 2
    assert health_map["backup"].healthy is True

    # Offline fallback when no providers available
    empty_router = LLMRouter(providers=[])
    fb = await empty_router.generate([LLMMessage(role="user", content="नमस्ते")])
    assert fb.success and fb.provider == "offline_fallback"
    assert "ऑफ़लाइन" in fb.text


@pytest.mark.asyncio
async def test_stt_and_tts_routers():
    def _stt_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hello maya", "language": "en"})

    cloud_stt = OpenAICompatibleSTTProvider(
        api_key="gsk_test_1234567890",
        transport=httpx.MockTransport(_stt_handler),
    )
    stt_router = STTRouter(providers=[cloud_stt, MockSTTProvider()])
    res = await stt_router.transcribe(b"RIFF....", mime_type="audio/wav", language="en")
    assert res.success and res.text == "hello maya"

    tts_router = TTSRouter(providers=[BrowserSpeechFallbackProvider()])
    tts_res = await tts_router.synthesize("Hello Maya", language="en")
    assert tts_res.success and tts_res.use_browser_speech is True


@pytest.mark.asyncio
async def test_llm_router_blocks_silent_external_takeover_in_native_mode():
    class FailingNativeMock(MockLLMProvider):
        @property
        def provider_name(self) -> str:
            return "maya_native"

    class ExternalGeminiSpy(MockLLMProvider):
        def __init__(self):
            super().__init__(canned_response="EXTERNAL_SHOULD_NOT_RUN")
            self.called = False

        @property
        def provider_name(self) -> str:
            return "gemini"

        async def generate(self, *args, **kwargs):
            self.called = True
            return await super().generate(*args, **kwargs)

    native = FailingNativeMock(simulate_error="native checkpoint unloaded", error_code=LLMErrorCode.NOT_CONFIGURED)
    gemini_spy = ExternalGeminiSpy()
    router = LLMRouter(
        providers=[native, gemini_spy],
        default_provider="maya_native",
        allow_external_fallback=False,
        max_retries=0,
    )
    resp = await router.generate([LLMMessage(role="user", content="Hello MAYA")])
    assert gemini_spy.called is False
    assert resp.provider == "offline_fallback"
    assert resp.metadata.get("external_fallback_blocked") is True
    assert resp.metadata.get("native_unavailable") is True
