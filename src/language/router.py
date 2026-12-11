"""MAYA Multilingual Language Router.

Handles language detection mapping, text normalization, and localized response templates
for English, Hindi, and Marathi.
"""

from datetime import datetime
import logging
from typing import Optional

logger = logging.getLogger("MAYA.LanguageRouter")


class LanguageRouter:
    """Routes user text and orchestrates localized responses across English, Hindi, and Marathi."""

    SUPPORTED_LANGUAGES = ["en", "hi", "mr"]

    LANGUAGE_NAMES = {
        "en": "English",
        "hi": "Hindi (हिन्दी)",
        "mr": "Marathi (मराठी)",
    }

    def __init__(self, default_language: str = "en"):
        self.default_language = default_language if default_language in self.SUPPORTED_LANGUAGES else "en"

    def normalize_language_code(self, lang_code: Optional[str]) -> str:
        """Normalizes and maps detected language codes to supported set ('en', 'hi', 'mr')."""
        if not lang_code:
            return self.default_language
        code = lang_code.lower().strip()
        if code in ("en", "english"):
            return "en"
        elif code in ("hi", "hindi", "hin"):
            return "hi"
        elif code in ("mr", "marathi", "mar"):
            return "mr"
        else:
            logger.info(f"Detected language '{lang_code}' outside en/hi/mr. Defaulting to '{self.default_language}'.")
            return self.default_language

    def get_localized_greeting(self, language: str) -> str:
        """Returns standard greeting in requested language."""
        if language == "hi":
            return "नमस्ते! मैं माया हूँ, आपकी व्यक्तिगत एआई सहायक। मैं आपकी क्या मदद कर सकती हूँ?"
        elif language == "mr":
            return "नमस्कार! मी माया आहे, आपली वैयक्तिक एआय सहाय्यक. मी आपल्याला कशी मदत करू शकते?"
        else:
            return "Hello! I am Maya, your personal AI assistant. How can I help you today?"

    def get_localized_wellbeing(self, language: str) -> str:
        """Returns polite, natural well-being response in requested language."""
        if language == "hi":
            return "मैं ठीक हूँ, धन्यवाद! मैं आपकी क्या मदद कर सकती हूँ?"
        elif language == "mr":
            return "मी मजेत आहे, धन्यवाद! मी आपल्याला कशी मदत करू शकते?"
        else:
            return "I am doing well, thank you! How can I help you today?"

    def get_localized_status(self, language: str, online_available: bool, offline_languages: list[str]) -> str:
        """Returns system status message."""
        langs_str = ", ".join([self.LANGUAGE_NAMES.get(l, l) for l in offline_languages])
        online_str = "online (Azure Ava)" if online_available else "offline mode (Piper/Local)"

        if language == "hi":
            return f"माया सक्रिय है और {online_str} पर चल रही है। उपलब्ध भाषाएँ हैं: {langs_str}।"
        elif language == "mr":
            return f"माया सक्रिय आहे आणि {online_str} वर चालत आहे. उपलब्ध भाषा: {langs_str}."
        else:
            return f"Maya is active and running in {online_str}. Supported speech languages are: {langs_str}."

    def get_localized_time(self, language: str, now: Optional[datetime] = None) -> str:
        """Formats current local time in requested language."""
        dt = now or datetime.now()
        time_str = dt.strftime("%I:%M %p")

        if language == "hi":
            period = "सुबह" if dt.hour < 12 else ("दोपहर" if dt.hour < 17 else "शाम")
            return f"अभी {period} के {dt.strftime('%I')} बजकर {dt.strftime('%M')} मिनट हुए हैं।"
        elif language == "mr":
            period = "सकाळचे" if dt.hour < 12 else ("दुपारचे" if dt.hour < 17 else "संध्याकाळचे")
            return f"आता {period} {dt.strftime('%I')} वाजून {dt.strftime('%M')} मिनिटे झाली आहेत."
        else:
            return f"The current time is {time_str}."

    def get_localized_date(self, language: str, now: Optional[datetime] = None) -> str:
        """Formats current date in requested language."""
        dt = now or datetime.now()
        date_str = dt.strftime("%A, %B %d, %Y")

        if language == "hi":
            return f"आज {dt.strftime('%d/%m/%Y')} है।"
        elif language == "mr":
            return f"आजची तारीख {dt.strftime('%d/%m/%Y')} आहे."
        else:
            return f"Today is {date_str}."

    def get_localized_datetime(self, language: str, now: Optional[datetime] = None) -> str:
        """Formats current local date and time in requested language."""
        dt = now or datetime.now()
        # 12-hour format with AM/PM
        time_str = dt.strftime("%I:%M %p")
        date_str = dt.strftime("%A, %B %d, %Y")

        if language == "hi":
            # Map Hindi day/time
            period = "सुबह" if dt.hour < 12 else ("दोपहर" if dt.hour < 17 else "शाम")
            return f"अभी {period} के {dt.strftime('%I')} बजकर {dt.strftime('%M')} मिनट हुए हैं, और आज {dt.strftime('%d/%m/%Y')} है।"
        elif language == "mr":
            period = "सकाळचे" if dt.hour < 12 else ("दुपारचे" if dt.hour < 17 else "संध्याकाळचे")
            return f"आता {period} {dt.strftime('%I')} वाजून {dt.strftime('%M')} मिनिटे झाली आहेत, आणि आजची तारीख {dt.strftime('%d/%m/%Y')} आहे."
        else:
            return f"The current time is {time_str} on {date_str}."

    def get_localized_help(self, language: str) -> str:
        """Returns list of supported commands in requested language."""
        if language == "hi":
            return (
                "आप मुझसे ये पूछ सकते हैं:\n"
                "1. नमस्ते या हैलो\n"
                "2. समय या तारीख क्या है\n"
                "3. आपकी स्थिति या कौन हो आप\n"
                "4. सहायता या मदद\n"
                "5. बाहर निकलें या बंद करें"
            )
        elif language == "mr":
            return (
                "तुम्ही मला पुढील गोष्टी विचारू शकता:\n"
                "1. नमस्कार किंवा हॅलो\n"
                "2. वेळ किंवा तारीख काय आहे\n"
                "3. स्थिती किंवा तू कोण आहेस\n"
                "4. मदत\n"
                "5. बाहेर पडा किंवा बंद करा"
            )
        else:
            return (
                "You can ask me:\n"
                "1. Greetings ('Hello', 'Hi Maya')\n"
                "2. Current time or date ('What time is it?', 'What is today's date?')\n"
                "3. System status ('Who are you?', 'Status')\n"
                "4. Help ('What can you do?')\n"
                "5. Stop or Exit ('Stop', 'Quit')"
            )

    def get_localized_unknown(self, language: str) -> str:
        """Returns standard response for unknown/unsupported command."""
        if language == "hi":
            return "मैं आपकी आवाज़ सुन सकती हूँ, लेकिन मुझे अभी इस अनुरोध का उत्तर देना नहीं आता।"
        elif language == "mr":
            return "मी तुमचा आवाज ऐकू शकते, परंतु मला या विनंतीवर कशी प्रक्रिया करावी हे अद्याप माहित नाही."
        else:
            return "I can hear you, but I don't know how to handle that request yet."

    def get_localized_marathi_tts_diagnostic(self) -> str:
        """Explains that Marathi speech output is unavailable because no Windows voice is installed."""
        return (
            "I processed your request in Marathi, but no Marathi text-to-speech voice is currently "
            "installed on this computer. You can install the Marathi Speech Language Pack in Windows Settings."
        )
