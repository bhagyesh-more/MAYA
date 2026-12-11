"""Base abstractions and data structures for MAYA Conversational AI Providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class LLMMessage:
    """Represents a single message in a conversation turn."""
    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class LLMResponse:
    """Standardized response from an LLM provider."""
    text: str
    provider: str
    model: str
    success: bool
    error_message: Optional[str] = None
    latency_seconds: float = 0.0
    tokens_used: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseLLMProvider(ABC):
    """Abstract interface that all LLM providers must implement."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the provider (e.g. 'gemini', 'mock', 'offline_fallback')."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the active model."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Checks if the provider is configured, authenticated, and reachable."""
        pass

    @abstractmethod
    def generate_response(
        self,
        messages: list[LLMMessage],
        max_tokens: int = 150,
        temperature: float = 0.7,
        timeout: float = 10.0,
    ) -> LLMResponse:
        """Generates a conversational response given a list of messages.

        Args:
            messages: Full conversation history including system prompt.
            max_tokens: Maximum tokens in the generated response.
            temperature: Creativity/variability parameter (0.0 to 1.0).
            timeout: Maximum seconds to wait for a response.

        Returns:
            LLMResponse containing the text and execution diagnostics.
        """
        pass
