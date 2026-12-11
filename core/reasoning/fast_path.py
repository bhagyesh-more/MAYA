"""Deterministic Fast-Path Command Router reusing legacy CommandHandler."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from core.context.language import LanguageRouter
from src.core.commands import CommandHandler, CommandResult


class FastPathRouter:
    """Wraps legacy CommandHandler for zero-latency deterministic commands (zero LLM cost)."""

    def __init__(self, language_router: Optional[LanguageRouter] = None):
        self.router = language_router or LanguageRouter()
        # Pass conversation_manager=None so non-matching queries return UNKNOWN instead of calling legacy sync LLM
        self._handler = CommandHandler(language_router=self.router, conversation_manager=None)

    def try_handle(
        self,
        text: str,
        language: str = "en",
        active_llm_provider: str = "offline_fallback",
        voice_available: bool = True,
        now: Optional[datetime] = None,
    ) -> Optional[CommandResult]:
        res = self._handler.handle_command(
            text=text,
            detected_language=language,
            online_tts_available=voice_available,
            offline_languages=["en", "hi", "mr"],
            now=now,
        )
        if res.command_type == "UNKNOWN":
            return None
        if res.command_type == "STATUS":
            res.response_text = self.router.get_cloud_status(
                language=res.language,
                active_llm_provider=active_llm_provider,
                voice_available=voice_available,
            )
        return res
