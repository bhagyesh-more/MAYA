"""MAYA Cloud Language Router reusing legacy multilingual heuristics."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from src.language.router import LanguageRouter as LegacyLanguageRouter


class LanguageRouter(LegacyLanguageRouter):
    """Extends legacy LanguageRouter with cloud-first status descriptions."""

    def get_cloud_status(
        self,
        language: str,
        active_llm_provider: str,
        voice_available: bool,
        supported_languages: Optional[List[str]] = None,
    ) -> str:
        langs = supported_languages or self.SUPPORTED_LANGUAGES
        langs_str = ", ".join(self.LANGUAGE_NAMES.get(l, l) for l in langs)
        voice_str = "voice + text ready" if voice_available else "text ready"
        if language == "hi":
            return f"माया क्लाउड कोर सक्रिय है ({active_llm_provider}, {voice_str})। भाषाएँ: {langs_str}।"
        if language == "mr":
            return f"माया क्लाउड कोर सक्रिय आहे ({active_llm_provider}, {voice_str}). उपलब्ध भाषा: {langs_str}."
        return f"MAYA cloud core is active ({active_llm_provider}, {voice_str}). Supported languages: {langs_str}."
