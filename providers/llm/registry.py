"""LLM Provider Registry, Retries, Health Tracking, and Automatic Fallback Router."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import AsyncIterator, Dict, List, Optional

from providers.llm.base import (
    BaseLLMProvider,
    LLMErrorCode,
    LLMMessage,
    LLMResponse,
    LLMStreamChunk,
    ProviderHealth,
    ToolSpec,
)
from providers.llm.fallback import OfflineFallbackProvider


EXTERNAL_PROVIDER_IDS = frozenset({"gemini", "openai", "groq"})


class LLMRouter:
    """Routes LLM calls across configured providers with strict native-first isolation."""

    def __init__(
        self,
        providers: Optional[List[BaseLLMProvider]] = None,
        default_provider: str = "maya_native",
        max_retries: int = 1,
        retry_backoff_seconds: float = 0.3,
        allow_external_fallback: bool = False,
    ):
        self._providers: Dict[str, BaseLLMProvider] = {}
        self._order: List[str] = []
        self._health: Dict[str, ProviderHealth] = {}
        self.default_provider = default_provider
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.allow_external_fallback = allow_external_fallback
        self._fallback = OfflineFallbackProvider()

        for p in providers or []:
            self.register(p)

    def register(self, provider: BaseLLMProvider) -> None:
        name = provider.provider_name
        self._providers[name] = provider
        if name not in self._order:
            self._order.append(name)
        self._health[name] = ProviderHealth(
            provider=name,
            model=provider.model_name,
            available=provider.is_available(),
            healthy=provider.is_available(),
        )

    def list_providers(self) -> List[ProviderHealth]:
        out: List[ProviderHealth] = []
        for name in self._order:
            p = self._providers[name]
            h = self._health[name]
            h.available = p.is_available()
            out.append(h)
        return out

    def _is_blocked_external(self, name: str) -> bool:
        if self.allow_external_fallback:
            return False
        if self.default_provider == "maya_native" and name in EXTERNAL_PROVIDER_IDS:
            return True
        return False

    def _candidate_chain(self, preferred_provider: Optional[str]) -> List[BaseLLMProvider]:
        ordered_names: List[str] = []
        if preferred_provider and preferred_provider in self._providers and not self._is_blocked_external(preferred_provider):
            ordered_names.append(preferred_provider)
        if (
            self.default_provider in self._providers
            and self.default_provider not in ordered_names
            and not self._is_blocked_external(self.default_provider)
        ):
            ordered_names.append(self.default_provider)
        if not (self.default_provider == "maya_native" and not self.allow_external_fallback):
            for name in self._order:
                if name not in ordered_names and not self._is_blocked_external(name):
                    ordered_names.append(name)
        return [self._providers[n] for n in ordered_names if self._providers[n].is_available()]

    def _record_outcome(self, name: str, resp: LLMResponse) -> None:
        h = self._health.get(name)
        if not h:
            return
        h.total_requests += 1
        h.last_checked_at = datetime.now(timezone.utc)
        if resp.success:
            h.healthy = True
            h.consecutive_failures = 0
            h.last_error = None
            lat_ms = resp.latency_seconds * 1000.0
            if h.avg_latency_ms == 0.0:
                h.avg_latency_ms = lat_ms
            else:
                h.avg_latency_ms = (h.avg_latency_ms * 0.8) + (lat_ms * 0.2)
        else:
            h.total_failures += 1
            h.consecutive_failures += 1
            h.last_error = resp.error_message
            if h.consecutive_failures >= 3:
                h.healthy = False

    async def generate(
        self,
        messages: List[LLMMessage],
        preferred_provider: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 15.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> LLMResponse:
        candidates = self._candidate_chain(preferred_provider)
        errors: List[str] = []

        for provider in candidates:
            for attempt in range(self.max_retries + 1):
                resp = await provider.generate(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=timeout,
                    tools=tools,
                )
                self._record_outcome(provider.provider_name, resp)
                if resp.success and (resp.text.strip() or resp.tool_calls):
                    return resp

                errors.append(f"{provider.provider_name}: {resp.error_message}")
                # Do not retry auth or config errors
                if resp.error_code in (LLMErrorCode.AUTH_ERROR, LLMErrorCode.NOT_CONFIGURED):
                    break
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff_seconds * (attempt + 1))

        fallback_resp = await self._fallback.generate(messages, max_tokens, temperature, timeout, tools)
        if errors:
            fallback_resp.metadata["upstream_errors"] = errors
        if self.default_provider == "maya_native" and not self.allow_external_fallback:
            fallback_resp.metadata["native_unavailable"] = True
            fallback_resp.metadata["external_fallback_blocked"] = True
        return fallback_resp

    async def stream(
        self,
        messages: List[LLMMessage],
        preferred_provider: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 20.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        candidates = self._candidate_chain(preferred_provider)
        if not candidates:
            async for ch in self._fallback.stream(messages, max_tokens, temperature, timeout, tools):
                yield ch
            return

        primary = candidates[0]
        emitted_any = False
        async for ch in primary.stream(messages, max_tokens, temperature, timeout, tools):
            if ch.delta:
                emitted_any = True
            if ch.done and not emitted_any and ch.finish_reason not in ("stop", None):
                # Fall back cleanly if primary failed before yielding tokens
                break
            yield ch
            if ch.done:
                return

        async for ch in self._fallback.stream(messages, max_tokens, temperature, timeout, tools):
            yield ch
