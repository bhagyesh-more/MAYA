"""OpenAI-Compatible Async LLM Provider (OpenAI, Groq, OpenRouter, Ollama)."""

from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from providers.llm.base import (
    BaseLLMProvider,
    LLMErrorCode,
    LLMMessage,
    LLMResponse,
    LLMStreamChunk,
    ToolCall,
    ToolSpec,
)
from security.secrets.manager import is_configured_secret, mask_secret, redact_secrets


class OpenAICompatibleProvider(BaseLLMProvider):
    """Generic async provider for OpenAI, Groq, Together, and local Ollama endpoints."""

    def __init__(
        self,
        provider_id: str = "openai",
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        model: str = "gpt-4o-mini",
        require_api_key: bool = True,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self._provider_id = provider_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.require_api_key = require_api_key
        self._transport = transport

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleProvider(provider={self._provider_id!r}, "
            f"model={self.model!r}, api_key={mask_secret(self.api_key)!r})"
        )

    @property
    def provider_name(self) -> str:
        return self._provider_id

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def supports_tools(self) -> bool:
        return True

    def is_available(self) -> bool:
        if not self.base_url:
            return False
        if not self.require_api_key:
            return True
        return is_configured_secret(self.api_key, min_length=12)

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        messages: List[LLMMessage],
        max_tokens: int,
        temperature: float,
        stream: bool = False,
        tools: Optional[List[ToolSpec]] = None,
    ) -> Dict[str, Any]:
        formatted_msgs: List[Dict[str, Any]] = []
        for msg in messages:
            item: Dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.name:
                item["name"] = msg.name
            if msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id
            formatted_msgs.append(item)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": formatted_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        return payload

    async def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 15.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> LLMResponse:
        if not self.is_available():
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=f"Provider '{self.provider_name}' is not configured.",
                error_code=LLMErrorCode.NOT_CONFIGURED,
            )

        endpoint = f"{self.base_url}/chat/completions"
        payload = self._build_payload(messages, max_tokens, temperature, stream=False, tools=tools)
        start = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
                resp = await client.post(endpoint, headers=self._headers(), json=payload)
            latency = time.perf_counter() - start
            if resp.status_code != 200:
                code = LLMErrorCode.RATE_LIMITED if resp.status_code == 429 else (
                    LLMErrorCode.AUTH_ERROR if resp.status_code in (401, 403) else LLMErrorCode.PROVIDER_ERROR
                )
                return LLMResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_name,
                    success=False,
                    error_message=f"{self.provider_name} HTTP {resp.status_code}: {redact_secrets(resp.text[:200], (self.api_key,))}",
                    error_code=code,
                    latency_seconds=latency,
                )

            data = resp.json()
            choices = data.get("choices", [])
            if not choices:
                return LLMResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_name,
                    success=False,
                    error_message="Provider returned empty choices.",
                    error_code=LLMErrorCode.INVALID_RESPONSE,
                    latency_seconds=latency,
                )

            msg_obj = choices[0].get("message", {})
            text = (msg_obj.get("content") or "").strip()
            tool_calls: List[ToolCall] = []
            for tc in msg_obj.get("tool_calls", []) or []:
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except json.JSONDecodeError:
                    parsed_args = {"raw": raw_args}
                tool_calls.append(
                    ToolCall(
                        id=tc.get("id", "call_0"),
                        name=fn.get("name", ""),
                        arguments=parsed_args,
                    )
                )

            tokens = data.get("usage", {}).get("total_tokens")
            return LLMResponse(
                text=text,
                provider=self.provider_name,
                model=self.model_name,
                success=True,
                latency_seconds=latency,
                tokens_used=tokens,
                tool_calls=tool_calls,
            )

        except httpx.TimeoutException:
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=f"{self.provider_name} timed out after {timeout:.1f}s.",
                error_code=LLMErrorCode.TIMEOUT,
                latency_seconds=time.perf_counter() - start,
            )
        except Exception as exc:
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=redact_secrets(str(exc), (self.api_key,)),
                error_code=LLMErrorCode.NETWORK_ERROR,
                latency_seconds=time.perf_counter() - start,
            )

    async def stream(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 20.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        if not self.is_available():
            yield LLMStreamChunk(delta="", done=True, finish_reason=LLMErrorCode.NOT_CONFIGURED.value)
            return

        endpoint = f"{self.base_url}/chat/completions"
        payload = self._build_payload(messages, max_tokens, temperature, stream=True, tools=tools)

        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
                async with client.stream("POST", endpoint, headers=self._headers(), json=payload) as resp:
                    if resp.status_code != 200:
                        yield LLMStreamChunk(delta="", done=True, finish_reason=f"http_{resp.status_code}")
                        return
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        for ch in chunk.get("choices", []):
                            delta = ch.get("delta", {})
                            content = delta.get("content")
                            if content:
                                yield LLMStreamChunk(delta=content, done=False)
            yield LLMStreamChunk(delta="", done=True, finish_reason="stop")
        except Exception:
            yield LLMStreamChunk(delta="", done=True, finish_reason=LLMErrorCode.NETWORK_ERROR.value)
