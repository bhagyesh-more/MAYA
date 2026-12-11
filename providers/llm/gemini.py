"""Async Google Gemini LLM Provider adapted from MAYA legacy GeminiLLMProvider."""

from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional
import uuid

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


class GeminiLLMProvider(BaseLLMProvider):
    """Async Google Gemini REST/SSE provider with tool calling and secret redaction."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-2.5-flash",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.api_key = api_key
        self.model = model
        self._transport = transport

    def __repr__(self) -> str:
        return f"GeminiLLMProvider(model={self.model!r}, api_key={mask_secret(self.api_key)!r})"

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def supports_tools(self) -> bool:
        return True

    def is_available(self) -> bool:
        return is_configured_secret(self.api_key, min_length=20)

    def _build_payload(
        self,
        messages: List[LLMMessage],
        max_tokens: int,
        temperature: float,
        tools: Optional[List[ToolSpec]] = None,
    ) -> Dict[str, Any]:
        system_parts: List[str] = []
        contents: List[Dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                contents.append({"role": "model", "parts": [{"text": msg.content}]})
            elif msg.role == "tool":
                contents.append({
                    "role": "user",
                    "parts": [{"text": f"[Tool Result {msg.name or ''}] {msg.content}"}],
                })

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [{
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in tools
                ]
            }]
        return payload

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    def _normalize_http_error(self, status_code: int, body_text: str, latency: float) -> LLMResponse:
        safe_body = redact_secrets(body_text[:250], extra_secrets=(self.api_key,))
        if status_code == 429:
            code = LLMErrorCode.RATE_LIMITED
            msg = "Gemini rate limit exceeded (HTTP 429)."
        elif status_code in (401, 403):
            code = LLMErrorCode.AUTH_ERROR
            msg = f"Gemini authentication failed (HTTP {status_code})."
        else:
            code = LLMErrorCode.PROVIDER_ERROR
            msg = f"Gemini API HTTP {status_code}: {safe_body}"
        return LLMResponse(
            text="",
            provider=self.provider_name,
            model=self.model_name,
            success=False,
            error_message=msg,
            error_code=code,
            latency_seconds=latency,
        )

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
                error_message="Gemini API key is not configured.",
                error_code=LLMErrorCode.NOT_CONFIGURED,
            )

        endpoint = f"{self.BASE_URL}/{self.model}:generateContent"
        payload = self._build_payload(messages, max_tokens, temperature, tools)
        start = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
                resp = await client.post(endpoint, headers=self._headers(), json=payload)
            latency = time.perf_counter() - start
            if resp.status_code != 200:
                return self._normalize_http_error(resp.status_code, resp.text, latency)

            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return LLMResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_name,
                    success=False,
                    error_message="Gemini returned no candidates (filtered).",
                    error_code=LLMErrorCode.CONTENT_FILTERED,
                    latency_seconds=latency,
                )

            parts = candidates[0].get("content", {}).get("parts", [])
            text_chunks: List[str] = []
            tool_calls: List[ToolCall] = []
            for p in parts:
                if "text" in p:
                    text_chunks.append(p["text"])
                if "functionCall" in p:
                    fc = p["functionCall"]
                    tool_calls.append(
                        ToolCall(
                            id=f"call_{uuid.uuid4().hex[:12]}",
                            name=fc.get("name", ""),
                            arguments=fc.get("args", {}) or {},
                        )
                    )

            tokens = data.get("usageMetadata", {}).get("totalTokenCount")
            return LLMResponse(
                text="".join(text_chunks).strip(),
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
                error_message=f"Gemini request timed out after {timeout:.1f}s.",
                error_code=LLMErrorCode.TIMEOUT,
                latency_seconds=time.perf_counter() - start,
            )
        except Exception as exc:
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=f"Gemini communication error: {redact_secrets(str(exc), (self.api_key,))}",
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

        endpoint = f"{self.BASE_URL}/{self.model}:streamGenerateContent?alt=sse"
        payload = self._build_payload(messages, max_tokens, temperature, tools)
        collected_tools: List[ToolCall] = []

        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
                async with client.stream("POST", endpoint, headers=self._headers(), json=payload) as resp:
                    if resp.status_code != 200:
                        yield LLMStreamChunk(delta="", done=True, finish_reason=f"http_{resp.status_code}")
                        return
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw_json = line[5:].strip()
                        if raw_json == "[DONE]":
                            break
                        try:
                            chunk_obj = json.loads(raw_json)
                        except json.JSONDecodeError:
                            continue
                        for cand in chunk_obj.get("candidates", []):
                            for part in cand.get("content", {}).get("parts", []):
                                if "text" in part and part["text"]:
                                    yield LLMStreamChunk(delta=part["text"], done=False)
                                if "functionCall" in part:
                                    fc = part["functionCall"]
                                    collected_tools.append(
                                        ToolCall(
                                            id=f"call_{uuid.uuid4().hex[:12]}",
                                            name=fc.get("name", ""),
                                            arguments=fc.get("args", {}) or {},
                                        )
                                    )
            yield LLMStreamChunk(delta="", done=True, finish_reason="stop", tool_calls=collected_tools)
        except Exception:
            yield LLMStreamChunk(delta="", done=True, finish_reason=LLMErrorCode.NETWORK_ERROR.value)
