"""MAYA Hybrid TTS Dispatcher.

Orchestrates voice selection and seamless online-to-offline fallback across
English, Hindi, and Marathi.
"""

import logging
from typing import Optional
import numpy as np

from src.tts.azure_engine import AzureTTSEngine
from src.tts.base import BaseTTS, TTSResult
from src.tts.offline_engine import PiperTTSEngine, WindowsTTSEngine

logger = logging.getLogger("MAYA.TTS")


class HybridTTSDispatcher(BaseTTS):
    """Hybrid TTS Dispatcher managing Online Azure Ava and Offline fallback engines."""

    def __init__(
        self,
        azure_engine: Optional[AzureTTSEngine] = None,
        piper_engine: Optional[PiperTTSEngine] = None,
        windows_engine: Optional[WindowsTTSEngine] = None,
    ):
        self.azure = azure_engine or AzureTTSEngine()
        self.piper = piper_engine or PiperTTSEngine()
        self.windows = windows_engine or WindowsTTSEngine()

    def get_voice_catalog(self) -> dict:
        """Returns the current operational readiness of all TTS providers."""
        return {
            "online_azure": {
                "available": self.azure.is_available("en"),
                "voice": self.azure.voice_name,
                "has_credentials": self.azure.has_valid_credentials(),
                "supported_languages": self.azure.supported_languages(),
            },
            "offline_piper": {
                "available_languages": self.piper.supported_languages(),
                "models": self.piper.VOICE_MODELS,
            },
            "offline_windows": {
                "available_languages": self.windows.supported_languages(),
                "installed_voices": self.windows.get_installed_voice_summary(),
            },
        }

    def is_available(self, language: str = "en") -> bool:
        """Checks if at least one operational provider exists for the language."""
        return (
            self.azure.is_available(language)
            or self.piper.is_available(language)
            or self.windows.is_available(language)
        )

    def supported_languages(self) -> list[str]:
        """Returns union of all languages supported by any available provider."""
        langs = set()
        if self.azure.is_available("en"):
            langs.update(self.azure.supported_languages())
        langs.update(self.piper.supported_languages())
        langs.update(self.windows.supported_languages())
        return sorted(list(langs))

    def synthesize(
        self,
        text: str,
        language: str = "en",
        force_offline: bool = False,
    ) -> TTSResult:
        """Synthesizes speech with automatic graceful fallback.

        Routing Logic:
        1. English:
           - Try Azure (en-US-Ava) if online and not forced offline.
           - On failure / offline -> Fall back to Piper (en_US-lessac-medium).
           - On Piper failure -> Fall back to Windows SAPI (Zira).
        2. Hindi:
           - Route to Piper (hi_IN-priyamvada-medium).
           - Fall back to Windows SAPI if installed.
        3. Marathi:
           - Route to Windows SAPI (Aarohi) if installed.
           - If no voice installed, return clean unavailable result.
        """
        # --- Language: English ---
        if language == "en":
            if not force_offline and self.azure.is_available("en"):
                logger.info(f"Dispatching English TTS to Online Azure ({self.azure.voice_name})...")
                result = self.azure.synthesize(text, language="en")
                if result.success:
                    return result
                logger.warning(
                    f"Azure online synthesis failed: {result.error_message}. Falling back to offline engine..."
                )

            # Offline Fallback for English
            if self.piper.is_available("en"):
                logger.info("Dispatching English TTS to Offline Piper (en_US-lessac-medium)...")
                res_piper = self.piper.synthesize(text, language="en")
                if res_piper.success:
                    return res_piper

            # Secondary Offline Fallback for English (Windows SAPI)
            if self.windows.is_available("en"):
                logger.info("Dispatching English TTS to Windows SAPI (Microsoft Zira)...")
                return self.windows.synthesize(text, language="en")

            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=16000,
                duration_seconds=0.0,
                inference_time_seconds=0.0,
                real_time_factor=0.0,
                provider="dispatcher",
                voice_id="none",
                language="en",
                success=False,
                error_message="No online or offline TTS provider succeeded for English.",
            )

        # --- Language: Hindi ---
        elif language == "hi":
            if self.piper.is_available("hi"):
                logger.info("Dispatching Hindi TTS to Offline Piper (hi_IN-priyamvada-medium)...")
                result = self.piper.synthesize(text, language="hi")
                if result.success:
                    return result

            if self.windows.is_available("hi"):
                logger.info("Dispatching Hindi TTS to Windows SAPI...")
                return self.windows.synthesize(text, language="hi")

            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=22050,
                duration_seconds=0.0,
                inference_time_seconds=0.0,
                real_time_factor=0.0,
                provider="dispatcher",
                voice_id="none",
                language="hi",
                success=False,
                error_message="Hindi TTS requested, but Piper Hindi model and Windows Hindi voice are unavailable.",
            )

        # --- Language: Marathi ---
        elif language == "mr":
            if self.windows.is_available("mr"):
                logger.info("Dispatching Marathi TTS to Windows SAPI (Aarohi)...")
                return self.windows.synthesize(text, language="mr")

            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=22050,
                duration_seconds=0.0,
                inference_time_seconds=0.0,
                real_time_factor=0.0,
                provider="dispatcher",
                voice_id="none",
                language="mr",
                success=False,
                error_message=(
                    "Marathi TTS requested, but no Marathi voice is currently installed in Windows. "
                    "To enable, install the Marathi Speech Language Pack in Windows Settings."
                ),
            )

        # --- Unsupported Language ---
        else:
            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=16000,
                duration_seconds=0.0,
                inference_time_seconds=0.0,
                real_time_factor=0.0,
                provider="dispatcher",
                voice_id="none",
                language=language,
                success=False,
                error_message=f"Unsupported language code '{language}'. Supported: {self.supported_languages()}",
            )
