"""MAYA LLM Providers Implementation.

Provides:
- MockLLMProvider: For testing multi-turn logic, timeouts, and error handling without external calls.
- OfflineFallbackProvider: Honest local fallback when no online provider is configured.
- GeminiLLMProvider: Implementation for Google Gemini API (REST-based, zero extra dependencies).
"""

import json
import logging
import time
from typing import Callable, Optional
import requests

from config.settings import GEMINI_API_KEY, GEMINI_MODEL
from src.core.llm_base import BaseLLMProvider, LLMMessage, LLMResponse

logger = logging.getLogger("MAYA.LLMProvider")


class MockLLMProvider(BaseLLMProvider):
    """Mock provider for deterministic testing of conversation and assistant layers."""

    def __init__(
        self,
        canned_response: str = "This is a mock conversational response from MAYA.",
        simulate_error: Optional[str] = None,
        simulate_latency: float = 0.0,
        available: bool = True,
    ):
        self._canned_response = canned_response
        self._simulate_error = simulate_error
        self._simulate_latency = simulate_latency
        self._available = available
        self.call_count = 0
        self.last_messages: list[LLMMessage] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return "mock-model-v1"

    def is_available(self) -> bool:
        return self._available

    def set_canned_response(self, text: str):
        self._canned_response = text

    def set_simulate_error(self, error: Optional[str]):
        self._simulate_error = error

    def generate_response(
        self,
        messages: list[LLMMessage],
        max_tokens: int = 150,
        temperature: float = 0.7,
        timeout: float = 10.0,
    ) -> LLMResponse:
        self.call_count += 1
        self.last_messages = list(messages)

        if self._simulate_latency > 0:
            time.sleep(min(self._simulate_latency, timeout))

        if self._simulate_error:
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=self._simulate_error,
                latency_seconds=self._simulate_latency,
            )

        return LLMResponse(
            text=self._canned_response,
            provider=self.provider_name,
            model=self.model_name,
            success=True,
            latency_seconds=self._simulate_latency,
            tokens_used=len(self._canned_response.split()),
        )


class OfflineFallbackProvider(BaseLLMProvider):
    """Honest local fallback when no online conversational model is active."""

    def __init__(self):
        pass

    @property
    def provider_name(self) -> str:
        return "offline_fallback"

    @property
    def model_name(self) -> str:
        return "offline-rule-based"

    def is_available(self) -> bool:
        return True

    def generate_response(
        self,
        messages: list[LLMMessage],
        max_tokens: int = 150,
        temperature: float = 0.7,
        timeout: float = 10.0,
    ) -> LLMResponse:
        # Determine language from last message or default to English
        last_user_msg = ""
        for m in reversed(messages):
            if m.role == "user":
                last_user_msg = m.content
                break

        # Check for Devanagari characters
        is_devanagari = any("\u0900" <= c <= "\u097F" for c in last_user_msg)
        marathi_markers = ["आहे", "आहेस", "करा", "सांगा", "माहित", "काय", "कशी", "मला", "तुम्ही", "आपण", "नाही", "होते", "होता"]
        is_marathi = is_devanagari and any(w in last_user_msg for w in marathi_markers)

        if is_marathi:
            msg = (
                "मी सध्या ऑफलाइन मोडमध्ये काम करत आहे. आपण मला वेळ, तारीख, स्थिती "
                "किंवा मदतीबद्दल विचारू शकता."
            )
        elif is_devanagari:
            msg = (
                "मैं वर्तमान में ऑफ़लाइन मोड में चल रही हूँ। आप मुझसे समय, तारीख, स्थिति, "
                "या सहायता के बारे में पूछ सकते हैं।"
            )
        else:
            msg = (
                "I am currently running in offline mode without an active conversational AI provider. "
                "You can still ask me about the time, date, system status, or supported commands."
            )

        return LLMResponse(
            text=msg,
            provider=self.provider_name,
            model=self.model_name,
            success=True,
            latency_seconds=0.001,
            tokens_used=len(msg.split()),
        )


class GeminiLLMProvider(BaseLLMProvider):
    """Google Gemini API Provider implemented via standard REST requests."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key if api_key is not None else GEMINI_API_KEY
        self.model = model if model is not None else GEMINI_MODEL

    def __repr__(self) -> str:
        masked = f"{'*' * 8}{self.api_key[-4:]}" if (self.api_key and len(self.api_key) >= 4) else "<NOT_CONFIGURED>"
        return f"GeminiLLMProvider(model={self.model!r}, api_key={masked!r})"

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self.model

    def has_valid_credentials(self) -> bool:
        """Checks if configured API key is present and non-placeholder."""
        if not self.api_key:
            return False
        clean = self.api_key.strip()
        if clean in ("your_gemini_api_key_here", "<NOT_CONFIGURED>", ""):
            return False
        return len(clean) >= 20

    def is_available(self) -> bool:
        """Returns True only when a valid credential is provided."""
        return self.has_valid_credentials()

    def generate_response(
        self,
        messages: list[LLMMessage],
        max_tokens: int = 150,
        temperature: float = 0.7,
        timeout: float = 10.0,
    ) -> LLMResponse:
        """Invokes the Google Gemini REST API using the conversation history."""
        if not self.is_available():
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message="Gemini API key is not configured or is invalid.",
            )

        start_time = time.perf_counter()

        # Format Gemini contents payload
        system_instruction = None
        contents = []

        for msg in messages:
            if msg.role == "system":
                system_instruction = {"parts": [{"text": msg.content}]}
            elif msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                contents.append({"role": "model", "parts": [{"text": msg.content}]})

        payload = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction

        # Secure transport: Key is passed exclusively via x-goog-api-key header, NEVER in URL
        endpoint = f"{self.BASE_URL}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        try:
            resp = requests.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            latency = time.perf_counter() - start_time

            if resp.status_code == 200:
                data = resp.json()
                try:
                    candidates = data.get("candidates", [])
                    if not candidates:
                        return LLMResponse(
                            text="",
                            provider=self.provider_name,
                            model=self.model_name,
                            success=False,
                            error_message="Gemini returned no response candidates (filtered).",
                            latency_seconds=latency,
                        )
                    candidate = candidates[0]
                    content_parts = candidate.get("content", {}).get("parts", [])
                    out_text = "".join(p.get("text", "") for p in content_parts).strip()
                    tokens_used = data.get("usageMetadata", {}).get("totalTokenCount")

                    return LLMResponse(
                        text=out_text,
                        provider=self.provider_name,
                        model=self.model_name,
                        success=True,
                        latency_seconds=latency,
                        tokens_used=tokens_used,
                    )
                except Exception as parse_err:
                    err_str = str(parse_err)
                    if self.api_key and self.api_key in err_str:
                        err_str = err_str.replace(self.api_key, "[REDACTED_API_KEY]")
                    return LLMResponse(
                        text="",
                        provider=self.provider_name,
                        model=self.model_name,
                        success=False,
                        error_message=f"Error parsing Gemini response JSON: {err_str}",
                        latency_seconds=latency,
                    )
            elif resp.status_code == 429:
                return LLMResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_name,
                    success=False,
                    error_message="Gemini rate limit exceeded (HTTP 429). Please wait before retrying.",
                    latency_seconds=latency,
                )
            elif resp.status_code in (401, 403):
                return LLMResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_name,
                    success=False,
                    error_message=f"Gemini authentication failed (HTTP {resp.status_code}). Check your API key.",
                    latency_seconds=latency,
                )
            else:
                resp_text = resp.text[:200]
                if self.api_key and self.api_key in resp_text:
                    resp_text = resp_text.replace(self.api_key, "[REDACTED_API_KEY]")
                return LLMResponse(
                    text="",
                    provider=self.provider_name,
                    model=self.model_name,
                    success=False,
                    error_message=f"Gemini API HTTP Error {resp.status_code}: {resp_text}",
                    latency_seconds=latency,
                )

        except requests.exceptions.Timeout:
            latency = time.perf_counter() - start_time
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=f"Gemini request timed out after {timeout:.1f} seconds.",
                latency_seconds=latency,
            )
        except requests.exceptions.RequestException as net_err:
            latency = time.perf_counter() - start_time
            err_str = str(net_err)
            if self.api_key and self.api_key in err_str:
                err_str = err_str.replace(self.api_key, "[REDACTED_API_KEY]")
            return LLMResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                success=False,
                error_message=f"Network error communicating with Gemini API: {err_str}",
                latency_seconds=latency,
            )
