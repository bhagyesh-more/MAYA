"""MAYA Multi-Turn Conversation Manager.

Maintains in-memory conversation history, enforces turn limits, injects MAYA's
concise spoken-oriented system prompt, and coordinates with replaceable LLM providers.
"""

import logging
import re
from typing import Optional

from config.settings import CONVERSATION_MAX_TOKENS, CONVERSATION_MAX_TURNS
from src.core.llm_base import BaseLLMProvider, LLMMessage, LLMResponse
from src.core.llm_provider import OfflineFallbackProvider

logger = logging.getLogger("MAYA.Conversation")

DEFAULT_SYSTEM_PROMPT = (
    "You are MAYA, a polite, intelligent, and helpful personal AI assistant. "
    "Keep answers concise, clear, and natural (1 to 3 sentences suitable for spoken text-to-speech output). "
    "Support English, Hindi, and Marathi naturally according to the user's language. "
    "Never use markdown syntax such as asterisks, bold tags, backticks, or bullet points because your response is spoken aloud. "
    "Never generate shell commands, file operations, or code execution commands."
)


def clean_spoken_text(text: str) -> str:
    """Sanitizes text output from conversational LLM providers for natural speech output.

    Removes markdown formatting artifacts that speech synthesizers read aloud verbatim:
      - Bold/italic asterisks & underscores (**text**, *text*, __text__)
      - Code backticks (`code`, ```block```)
      - Header hash marks (# Header)
      - Markdown links ([anchor](url) -> anchor)
      - Bullet list markers (*, -, +) at line starts
      - Raw URLs
      - Consecutive whitespace / blank lines
    """
    if not text:
        return ""

    out = text

    # Remove fenced code block delimiters
    out = re.sub(r"```[a-zA-Z]*\n?", "", out)

    # Convert markdown links [anchor](url) to anchor text
    out = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", out)

    # Remove raw URLs
    out = re.sub(r"https?://\S+", "", out)

    # Remove bold / italic markers
    out = re.sub(r"\*\*([^*]+)\*\*", r"\1", out)
    out = re.sub(r"\*([^*]+)\*", r"\1", out)
    out = re.sub(r"__([^_]+)__", r"\1", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = out.replace("*", "").replace("`", "")

    # Remove header markers at line start
    out = re.sub(r"(?m)^\s*#{1,6}\s+", "", out)

    # Remove bullet markers at line start
    out = re.sub(r"(?m)^\s*[-*+]\s+", "", out)

    # Normalize whitespace
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n\s*\n+", "\n", out)
    out = "\n".join(line.strip() for line in out.splitlines() if line.strip())

    return out.strip()


class ConversationManager:
    """Manages multi-turn session history and generates conversational responses."""

    def __init__(
        self,
        provider: Optional[BaseLLMProvider] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_turns: int = CONVERSATION_MAX_TURNS,
        max_tokens: int = CONVERSATION_MAX_TOKENS,
    ):
        self.provider = provider or OfflineFallbackProvider()
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self._history: list[LLMMessage] = []

    @property
    def turn_count(self) -> int:
        """Returns the number of user turns currently in history."""
        return sum(1 for m in self._history if m.role == "user")

    def get_history(self) -> list[LLMMessage]:
        """Returns a copy of the current conversation history."""
        return list(self._history)

    def clear_history(self) -> str:
        """Clears all session conversation history from memory."""
        count = self.turn_count
        self._history.clear()
        logger.info(f"Cleared {count} turns from conversation history.")
        return "Conversation history cleared."

    def _build_full_messages(self, latest_user_text: str) -> list[LLMMessage]:
        """Assembles system prompt, recent history (truncated to max_turns), and latest turn."""
        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=self.system_prompt)
        ]

        # Calculate history window: max_turns * 2 messages (user + assistant)
        max_history_msgs = max(2, self.max_turns * 2)
        recent_history = self._history[-max_history_msgs:] if self._history else []

        messages.extend(recent_history)
        messages.append(LLMMessage(role="user", content=latest_user_text))
        return messages

    def send_message(
        self,
        user_text: str,
        language: str = "en",
        temperature: float = 0.7,
        timeout: float = 10.0,
    ) -> LLMResponse:
        """Sends a user utterance to the LLM provider and records the turn in history.

        Args:
            user_text: User transcription or prompt.
            language: Detected language code ('en', 'hi', 'mr').
            temperature: Sampling temperature for LLM.
            timeout: Network timeout in seconds.

        Returns:
            LLMResponse containing text and diagnostics.
        """
        clean_text = user_text.strip()
        if not clean_text:
            return LLMResponse(
                text="",
                provider=self.provider.provider_name,
                model=self.provider.model_name,
                success=False,
                error_message="Empty user message.",
            )

        # Assemble messages for the provider
        full_messages = self._build_full_messages(clean_text)

        # Generate response
        try:
            response = self.provider.generate_response(
                messages=full_messages,
                max_tokens=self.max_tokens,
                temperature=temperature,
                timeout=timeout,
            )
        except Exception as e:
            logger.error(f"Provider {self.provider.provider_name} raised unexpected exception: {e}")
            response = LLMResponse(
                text="",
                provider=self.provider.provider_name,
                model=self.provider.model_name,
                success=False,
                error_message=f"Provider exception: {str(e)}",
            )

        # If primary provider failed or is unavailable, use OfflineFallbackProvider
        if not response.success or not response.text.strip():
            logger.warning(
                f"Conversational provider '{self.provider.provider_name}' did not produce valid response: "
                f"{response.error_message}. Using offline fallback."
            )
            fallback_provider = OfflineFallbackProvider()
            fallback_resp = fallback_provider.generate_response(full_messages)
            # Retain error diagnostic in response metadata
            fallback_resp.metadata["original_provider"] = self.provider.provider_name
            fallback_resp.metadata["original_error"] = response.error_message
            return fallback_resp

        # Successful generation -> sanitize spoken response and commit turn to in-memory history
        cleaned_spoken_text = clean_spoken_text(response.text)
        spoken_text = cleaned_spoken_text if cleaned_spoken_text else response.text.strip()
        response.text = spoken_text

        self._history.append(LLMMessage(role="user", content=clean_text))
        self._history.append(LLMMessage(role="assistant", content=spoken_text))

        # Enforce memory turn limit
        max_msgs = self.max_turns * 2
        if len(self._history) > max_msgs:
            self._history = self._history[-max_msgs:]

        return response
