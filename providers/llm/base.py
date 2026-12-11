"""Provider-Independent LLM Abstractions, Tool Schemas, Streaming, and Health Tracking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional


class LLMErrorCode(str, Enum):
    """Normalized error categories across all LLM providers."""
    NONE = "none"
    NOT_CONFIGURED = "not_configured"
    AUTH_ERROR = "auth_error"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"
    CONTENT_FILTERED = "content_filtered"
    INVALID_RESPONSE = "invalid_response"
    PROVIDER_ERROR = "provider_error"


@dataclass
class ToolSpec:
    """Provider-neutral tool/function declaration."""
    name: str
    description: str
    parameters: Dict[str, Any]


@dataclass
class ToolCall:
    """Normalized tool invocation emitted by an LLM."""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LLMMessage:
    """Normalized conversational message."""
    role: str  # "system", "user", "assistant", "tool"
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None


@dataclass
class LLMStreamChunk:
    """Incremental token or tool-call delta from a streaming LLM call."""
    delta: str
    done: bool = False
    finish_reason: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)


@dataclass
class LLMResponse:
    """Standardized response across all MAYA LLM providers."""
    text: str
    provider: str
    model: str
    success: bool
    error_message: Optional[str] = None
    error_code: LLMErrorCode = LLMErrorCode.NONE
    latency_seconds: float = 0.0
    tokens_used: Optional[int] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderHealth:
    """Live health and circuit-breaker telemetry for an LLM provider."""
    provider: str
    model: str
    available: bool
    healthy: bool
    consecutive_failures: int = 0
    total_requests: int = 0
    total_failures: int = 0
    avg_latency_ms: float = 0.0
    last_error: Optional[str] = None
    last_checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class BaseLLMProvider(ABC):
    """Async provider-independent interface for MAYA conversational & reasoning models."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def supports_tools(self) -> bool:
        return False

    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    async def generate(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 15.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> LLMResponse:
        pass

    async def stream(
        self,
        messages: List[LLMMessage],
        max_tokens: int = 512,
        temperature: float = 0.7,
        timeout: float = 20.0,
        tools: Optional[List[ToolSpec]] = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Default streaming fallback that yields a single response chunk."""
        resp = await self.generate(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            tools=tools,
        )
        if resp.text:
            yield LLMStreamChunk(delta=resp.text, done=False)
        yield LLMStreamChunk(
            delta="",
            done=True,
            finish_reason="stop" if resp.success else resp.error_code.value,
            tool_calls=resp.tool_calls,
        )
