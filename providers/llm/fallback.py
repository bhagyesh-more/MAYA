"""Local Offline Fallback and Deterministic Mock LLM Providers."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, List, Optional

from providers.llm.base import (
    BaseLLMProvider,
    LLMErrorCode,
    LLMMessage,
    LLMResponse,
    LLMStreamChunk,
    ToolCall,
    ToolSpec,
)


class OfflineFallbackProvider(BaseLLMProvider):
    """Honest local fallback when no online LLM provider is configured or reachable.

    Preserves MAYA's English, Hindi, and Marathi Devanagari response heuristics.
    """

    @property
    def provider_name(self) -> str:
        return "offline_fallback"

    @property
    def model_name(self) -> str:
        return "offline-rule-based"

    def is_available(self) -> bool:
        return True

    async def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 15.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> LLMResponse:
        last_user_msg = ""
        for m in reversed(messages):
            if m.role == "user":
                last_user_msg = m.content
                break

        is_devanagari = any("\u0900" <= c <= "\u097F" for c in last_user_msg)
        marathi_markers = [
            "आहे", "आहेस", "करा", "सांगा", "माहित", "काय", "कशी",
            "मला", "तुम्ही", "आपण", "नाही", "होते", "होता",
        ]
        is_marathi = is_devanagari and any(w in last_user_msg for w in marathi_markers)

        if is_marathi:
            msg = (
                "मी सध्या ऑफलाइन किंवा मर्यादित मोडमध्ये काम करत आहे. "
                "आपण मला वेळ, तारीख, स्थिती, मेमरी किंवा कामांबद्दल विचारू शकता."
            )
        elif is_devanagari:
            msg = (
                "मैं वर्तमान में ऑफ़लाइन या सीमित मोड में काम कर रही हूँ। "
                "आप मुझसे समय, तारीख, स्थिति, मेमोरी या कार्यों के बारे में पूछ सकते हैं।"
            )
        else:
            msg = (
                "I am running without an active external LLM provider right now. "
                "I can still handle time, date, system status, memory lookups, tasks, and deterministic commands."
            )

        return LLMResponse(
            text=msg,
            provider=self.provider_name,
            model=self.model_name,
            success=True,
            latency_seconds=0.001,
            tokens_used=len(msg.split()),
        )


class MockLLMProvider(BaseLLMProvider):
    """Deterministic mock provider for automated testing of reasoning, streaming, and fallbacks."""

    def __init__(
        self,
        canned_response: str = "This is a mock response from MAYA.",
        simulate_error: Optional[str] = None,
        error_code: LLMErrorCode = LLMErrorCode.PROVIDER_ERROR,
        simulate_latency: float = 0.0,
        available: bool = True,
        canned_tool_calls: Optional[List[ToolCall]] = None,
    ):
        self._canned_response = canned_response
        self._simulate_error = simulate_error
        self._error_code = error_code
        self._simulate_latency = simulate_latency
        self._available = available
        self._canned_tool_calls = canned_tool_calls or []
        self.call_count = 0
        self.last_messages: List[LLMMessage] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "mock-model-v2"

    @property
    def supports_tools(self) -> bool:
        return True

    def is_available(self) -> bool:
        return self._available

    async def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 15.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> LLMResponse:
        self.call_count += 1
        self.last_messages = list(messages)
        if self._simulate_latency > 0:
            await asyncio.sleep(min(self._simulate_latency, timeout))

        if self._simulate_error:
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=self._simulate_error,
                error_code=self._error_code,
                latency_seconds=self._simulate_latency,
            )

        return LLMResponse(
            text=self._canned_response,
            provider=self.provider_name,
            model=self.model_name,
            success=True,
            latency_seconds=self._simulate_latency,
            tokens_used=len(self._canned_response.split()),
            tool_calls=list(self._canned_tool_calls),
        )

    async def stream(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 20.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        resp = await self.generate(messages, max_tokens, temperature, timeout, tools)
        if not resp.success:
            yield LLMStreamChunk(delta="", done=True, finish_reason=resp.error_code.value)
            return
        for word in resp.text.split(" "):
            yield LLMStreamChunk(delta=word + " ", done=False)
        yield LLMStreamChunk(delta="", done=True, finish_reason="stop", tool_calls=resp.tool_calls)
