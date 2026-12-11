"""MAYA Safe Command Parser and Dispatcher.

Handles:
- Greetings and conversational acknowledgements
- System status and identity
- Current date and local time
- Help and command listings
- Stop / Cancellation
- Clean Exit / Shutdown
- Unknown request handling
"""

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Optional

from src.language.router import LanguageRouter


@dataclass
class CommandResult:
    """Result of processing a recognized user utterance."""
    command_type: str
    response_text: str
    language: str
    should_exit: bool = False
    should_stop_audio: bool = False
    should_clear_history: bool = False
    details: Optional[dict] = None


class CommandHandler:
    """Matches user text against a safe, curated command catalog in English, Hindi, and Marathi."""

    def __init__(
        self,
        language_router: Optional[LanguageRouter] = None,
        conversation_manager: Optional[object] = None,
    ):
        self.router = language_router or LanguageRouter()
        self.conversation = conversation_manager

    def handle_command(
        self,
        text: str,
        detected_language: str = "en",
        online_tts_available: bool = False,
        offline_languages: Optional[list[str]] = None,
        now: Optional[datetime] = None,
    ) -> CommandResult:
        """Parses and executes a command safely.

        Args:
            text: Transcribed user speech or text input.
            detected_language: Language code ('en', 'hi', 'mr').
            online_tts_available: Status of online Azure TTS.
            offline_languages: List of offline TTS supported languages.
            now: Optional datetime override for deterministic testing.

        Returns:
            CommandResult with response text and control flags.
        """
        lang = self.router.normalize_language_code(detected_language)
        cleaned = text.strip().lower()
        # Remove common punctuation
        cleaned = re.sub(r"[?!.,।]", "", cleaned).strip()

        if not cleaned:
            return CommandResult(
                command_type="EMPTY",
                response_text="",
                language=lang,
            )

        offline_langs = offline_languages or ["en", "hi"]

        # Check for standalone greetings / well-being first
        if self._matches_greeting(cleaned):
            if self._matches_wellbeing(cleaned):
                resp_text = self.router.get_localized_wellbeing(lang)
                details = {"intent": "wellbeing"}
            else:
                resp_text = self.router.get_localized_greeting(lang)
                details = {"intent": "greeting"}

            return CommandResult(
                command_type="GREETING",
                response_text=resp_text,
                language=lang,
                details=details,
            )

        # Normalize target command text by stripping leading salutations or wake address
        # (e.g. "maya, what time is it" -> "what time is it")
        target_cmd = self._strip_salutation_prefix(cleaned)

        # 1. Exit / Shutdown
        if self._matches_exit(target_cmd) or self._matches_exit(cleaned):
            exit_msg = {
                "en": "Goodbye! Have a wonderful day.",
                "hi": "अलविदा! आपका दिन शुभ हो।",
                "mr": "निरोप! आपला दिवस चांगला जावो.",
            }.get(lang, "Goodbye!")
            return CommandResult(
                command_type="EXIT",
                response_text=exit_msg,
                language=lang,
                should_exit=True,
                should_stop_audio=True,
            )

        # 2. Stop / Cancellation
        if self._matches_stop(target_cmd) or self._matches_stop(cleaned):
            stop_msg = {
                "en": "Stopping playback.",
                "hi": "आवाज़ रोक दी गई है।",
                "mr": "आवाज थांबवला आहे.",
            }.get(lang, "Stopping playback.")
            return CommandResult(
                command_type="STOP",
                response_text=stop_msg,
                language=lang,
                should_stop_audio=True,
            )

        # 3. Clear History / Reset Conversation
        if self._matches_clear(target_cmd) or self._matches_clear(cleaned):
            if self.conversation and hasattr(self.conversation, "clear_history"):
                self.conversation.clear_history()
            clear_msg = {
                "en": "Conversation history cleared.",
                "hi": "बातचीत का इतिहास मिटा दिया गया है।",
                "mr": "संभाषणाचा इतिहास साफ केला आहे.",
            }.get(lang, "Conversation history cleared.")
            return CommandResult(
                command_type="CLEAR_HISTORY",
                response_text=clear_msg,
                language=lang,
                should_clear_history=True,
            )

        # 4. Help
        if self._matches_help(target_cmd) or self._matches_help(cleaned):
            return CommandResult(
                command_type="HELP",
                response_text=self.router.get_localized_help(lang),
                language=lang,
            )

        # 5. Date & Time
        if self._matches_datetime(target_cmd) or self._matches_datetime(cleaned):
            dt_text = target_cmd if self._matches_datetime(target_cmd) else cleaned
            intent = self._get_datetime_intent(dt_text)
            if intent == "date":
                resp_text = self.router.get_localized_date(lang, now=now)
            elif intent == "time":
                resp_text = self.router.get_localized_time(lang, now=now)
            else:
                resp_text = self.router.get_localized_datetime(lang, now=now)

            return CommandResult(
                command_type="DATETIME",
                response_text=resp_text,
                language=lang,
                details={"scope": intent},
            )

        # 6. Status & Identity
        if self._matches_status(target_cmd) or self._matches_status(cleaned):
            return CommandResult(
                command_type="STATUS",
                response_text=self.router.get_localized_status(lang, online_tts_available, offline_langs),
                language=lang,
            )

        # 7. Conversational Query (Route to ConversationManager if configured)
        if self.conversation and hasattr(self.conversation, "send_message"):
            llm_resp = self.conversation.send_message(text, language=lang)
            return CommandResult(
                command_type="CONVERSATION",
                response_text=llm_resp.text,
                language=lang,
                details={
                    "provider": llm_resp.provider,
                    "model": llm_resp.model,
                    "tokens_used": llm_resp.tokens_used,
                    "success": llm_resp.success,
                    "error_message": llm_resp.error_message,
                },
            )

        # 8. Fallback when no conversation provider is attached
        return CommandResult(
            command_type="UNKNOWN",
            response_text=self.router.get_localized_unknown(lang),
            language=lang,
        )

    def _strip_salutation_prefix(self, text: str) -> str:
        """Strips leading assistant address and conversational salutations."""
        pattern = r"^(?:(?:hello|hi|hey|hiya|greetings)\s+maya|(?:hello|hi|hey|hiya|greetings)|maya)\b[,\s]*"
        stripped = re.sub(pattern, "", text, count=1).strip()
        return stripped if stripped else text

    def _matches_any(self, text: str, english_keywords: list[str], indic_keywords: list[str]) -> bool:
        # Check English keywords with word boundaries
        for kw in english_keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", text):
                return True
        # Check Indic keywords with whitespace / boundary / substring match
        for kw in indic_keywords:
            if kw in text:
                return True
        return False

    def _matches_wellbeing(self, text: str) -> bool:
        """Matches polite well-being inquiries in English, Hindi, and Marathi."""
        en_patterns = [
            r"^how (are you|are you doing|is it going|do you do)(\s+today)?(\s+maya)?$",
            r"^how's it going(\s+today)?(\s+maya)?$",
            r"^how are things(\s+today)?(\s+maya)?$",
        ]
        for pat in en_patterns:
            if re.match(pat, text):
                return True

        indic_kw = ["कशी आहेस", "काय चाललंय", "कैसी हो", "कैसे हो"]
        if len(text.split()) <= 4:
            for kw in indic_kw:
                if kw in text:
                    return True

        return False

    def _matches_greeting(self, text: str) -> bool:
        """Matches standalone greetings in English, Hindi, and Marathi."""
        if self._matches_wellbeing(text):
            return True

        en_standalone_patterns = [
            r"^(hello|hi|hey|hiya|greetings)(\s+there)?(\s+maya)?(\s+please)?$",
            r"^good\s+(morning|afternoon|evening|day)(\s+maya)?$",
        ]
        for pat in en_standalone_patterns:
            if re.match(pat, text):
                return True

        indic_kw = ["नमस्ते", "नमस्कार", "प्रणाम", "हॅलो", "हाय"]
        if len(text.split()) <= 4:
            for kw in indic_kw:
                if kw in text:
                    return True

        return False

    def _matches_status(self, text: str) -> bool:
        """Matches system status and identity queries for MAYA."""
        status_patterns = [
            r"^(who|what) are you(\s+(today|now|please))?$",
            r"^what('s| is) your name(\s+please)?$",
            r"^what('s| is) (the )?(system )?status(\s+(check|report|now|please))?$",
            r"^(check|report|show) (the )?(system )?status(\s+(now|please))?$",
            r"^(system )?status(\s+(check|report|now|please))?$",
            r"^are you (running|active|alive|there|online)(\s+now|\s+today|\s+please)?$",
            r"^your name(\s+please)?$",
            r"^who is maya(\s+please)?$",
        ]
        for pat in status_patterns:
            if re.match(pat, text):
                return True

        indic_kw = ["तुम कौन हो", "तुम्हारा नाम क्या है", "स्थिति", "तू कोण आहेस", "तुझे नाव काय आहे"]
        if len(text.split()) <= 6:
            for kw in indic_kw:
                if kw in text:
                    return True

        return False

    def _matches_datetime(self, text: str) -> bool:
        """Matches queries for the current local time or today's date."""
        dt_patterns = [
            r"^(what('s| is)? (the |today's |todays )?(current )?(time|date|day))(\s+(now|today|please))?$",
            r"^(what('s| is)? (the )?)?(current )?(time and date|date and time)(\s+(now|today|please))?$",
            r"^what time is it(\s+(now|today|please))?$",
            r"^(tell me|give me) the (current )?(time|date|day)(\s+please)?$",
            r"^(tell me|give me) the (current )?(time and date|date and time)(\s+please)?$",
            r"^what day is (it|today)(\s+please)?$",
            r"^(current |today's |todays )?(time|date|day)(\s+(now|today|please))?$",
            r"^(time and date|date and time)$",
            r"^(time|date|clock)$",
        ]
        for pat in dt_patterns:
            if re.match(pat, text):
                return True

        indic_kw = ["समय", "कितने बजे", "तारीख", "आज का दिन", "वेळ", "काय वेळ", "आजची तारीख", "समय और तारीख", "वेळ आणि तारीख"]
        if len(text.split()) <= 6:
            for kw in indic_kw:
                if kw in text:
                    return True

        return False

    def _get_datetime_intent(self, text: str) -> str:
        """Determines whether a datetime query is date-focused, time-focused, or combined."""
        has_time = bool(re.search(r"\b(time|clock)\b", text)) or any(k in text for k in ["समय", "कितने बजे", "वेळ", "काय वेळ"])
        has_date = bool(re.search(r"\b(date|day)\b", text)) or any(k in text for k in ["तारीख", "आज का दिन", "आजची तारीख"])

        if has_time and has_date:
            return "both"
        elif has_date:
            return "date"
        else:
            return "time"

    def _matches_help(self, text: str) -> bool:
        """Matches requests for MAYA's command menu or capability overview."""
        help_patterns = [
            r"^help(\s+(me|please))?$",
            r"^what can you do(\s+for me)?$",
            r"^how (to|do i) use (you|maya)$",
            r"^(show|list|what are your|what are the) commands(\s+please)?$",
            r"^(what|which) commands (can i (use|ask|run)|do you (have|support))(\s+please)?$",
            r"^(supported )?commands(\s+please)?$",
            r"^options$",
        ]
        for pat in help_patterns:
            if re.match(pat, text):
                return True

        indic_kw = ["मदद", "सहायता", "क्या कर सकती हो", "मदत", "काय करू शकतेस"]
        if len(text.split()) <= 4:
            for kw in indic_kw:
                if kw in text:
                    return True

        return False

    def _matches_stop(self, text: str) -> bool:
        """Matches audio playback cancellation and silence commands."""
        stop_patterns = [
            r"^(please\s+)?(stop|quiet|silence|pause|shut\s+up)(\s+(playback|audio|music|now|please|it|maya))?$",
            r"^(cancel|pause)\s+(playback|audio|music)$",
            r"^stop$",
        ]
        for pat in stop_patterns:
            if re.match(pat, text):
                return True

        indic_kw = ["रुको", "रोको", "चुप", "शांत", "थांब", "बंद"]
        if len(text.split()) <= 3:
            for kw in indic_kw:
                if kw in text:
                    return True

        return False

    def _matches_exit(self, text: str) -> bool:
        """Matches clean exit and shutdown commands."""
        exit_patterns = [
            r"^(please\s+)?(exit|quit|bye|goodbye|shutdown|terminate|close)(\s+(now|please|maya|app))?$",
            r"^quit now$",
            r"^bye maya$",
            r"^goodbye maya$",
            r"^close now$",
        ]
        for pat in exit_patterns:
            if re.match(pat, text):
                return True

        indic_kw = ["अलविदा", "बाय", "बंद करो", "बाहेर पडा", "समाप्त"]
        if len(text.split()) <= 3:
            for kw in indic_kw:
                if kw in text:
                    return True

        return False

    def _matches_clear(self, text: str) -> bool:
        """Matches conversation history reset commands."""
        en_kw = ["clear history", "clear conversation", "reset chat", "reset conversation", "clear context", "forget this", "start over"]
        indic_kw = ["इतिहास मिटाओ", "चैट रीसेट करो", "बातचीत मिटाओ", "इतिहास साफ करा", "गप्पा साफ करा", "विसरून जा", "नवीन संभाषण", "संभाषण साफ करा"]
        return self._matches_any(text, en_kw, indic_kw)
