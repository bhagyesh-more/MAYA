"""Microsoft Azure Speech Text-to-Speech Engine for MAYA.

Supports high-definition neural voices including `en-US-Ava:DragonHDLatestNeural`
and `en-US-AvaMultilingualNeural`. Configurable via environment variables.
"""

from pathlib import Path
import time
from typing import Optional
import numpy as np

try:
    import azure.cognitiveservices.speech as speechsdk
except ImportError:
    speechsdk = None

from config.settings import (
    AZURE_SPEECH_KEY,
    AZURE_SPEECH_REGION,
    AZURE_SPEECH_VOICE,
    ONLINE_TTS_ENABLED,
)
from src.tts.base import BaseTTS, TTSResult


class AzureTTSEngine(BaseTTS):
    """Azure Speech TTS provider with configurable Ava neural voice."""

    def __init__(
        self,
        subscription_key: Optional[str] = None,
        region: Optional[str] = None,
        voice_name: Optional[str] = None,
        timeout_seconds: float = 3.0,
    ):
        self.subscription_key = subscription_key if subscription_key is not None else AZURE_SPEECH_KEY
        self.region = region if region is not None else AZURE_SPEECH_REGION
        self.voice_name = voice_name if voice_name is not None else AZURE_SPEECH_VOICE
        self.timeout_seconds = timeout_seconds

    def has_valid_credentials(self) -> bool:
        """Checks if configured credentials appear valid and non-placeholder."""
        if not self.subscription_key or self.subscription_key == "your_azure_speech_key_here":
            return False
        if not self.region or self.region == "your_region_here":
            return False
        return len(self.subscription_key.strip()) >= 16

    def is_available(self, language: str = "en") -> bool:
        """Checks whether Azure TTS is enabled, configured, and suitable for the language."""
        if speechsdk is None:
            return False
        if not ONLINE_TTS_ENABLED:
            return False
        if not self.has_valid_credentials():
            return False
        # en-US-Ava:DragonHDLatestNeural is strictly English-only
        if "DragonHDLatestNeural" in self.voice_name and language != "en":
            return False
        return True

    def supported_languages(self) -> list[str]:
        """Returns supported languages based on voice tier."""
        if "Multilingual" in self.voice_name:
            return ["en", "hi", "mr"]
        return ["en"]

    def synthesize(self, text: str, language: str = "en") -> TTSResult:
        """Synthesizes text via Azure Speech SDK into a numpy PCM array."""
        if not self.is_available(language):
            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=16000,
                duration_seconds=0.0,
                inference_time_seconds=0.0,
                real_time_factor=0.0,
                provider="azure",
                voice_id=self.voice_name,
                language=language,
                success=False,
                error_message="Azure TTS credentials missing or voice not available for this language.",
            )

        start_time = time.perf_counter()
        try:
            speech_config = speechsdk.SpeechConfig(
                subscription=self.subscription_key,
                region=self.region,
            )
            speech_config.speech_synthesis_voice_name = self.voice_name
            # 16kHz 16-bit mono PCM output
            speech_config.set_speech_synthesis_output_format(
                speechsdk.SpeechSynthesisOutputFormat.Raw16Khz16BitMonoPcm
            )

            # Synthesize directly to memory (no speaker output during synthesis)
            synthesizer = speechsdk.SpeechSynthesizer(
                speech_config=speech_config,
                audio_config=None,
            )

            result = synthesizer.speak_text_async(text).get()

            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                audio_bytes = result.audio_data
                audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
                sample_rate = 16000
                duration = len(audio_array) / sample_rate
                infer_time = time.perf_counter() - start_time
                rtf = infer_time / duration if duration > 0 else 0.0

                return TTSResult(
                    audio_data=audio_array,
                    sample_rate=sample_rate,
                    duration_seconds=duration,
                    inference_time_seconds=infer_time,
                    real_time_factor=rtf,
                    provider="azure",
                    voice_id=self.voice_name,
                    language=language,
                    success=True,
                )
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation_details = speechsdk.SpeechSynthesisCancellationDetails(result)
                infer_time = time.perf_counter() - start_time
                return TTSResult(
                    audio_data=np.array([], dtype=np.int16),
                    sample_rate=16000,
                    duration_seconds=0.0,
                    inference_time_seconds=infer_time,
                    real_time_factor=0.0,
                    provider="azure",
                    voice_id=self.voice_name,
                    language=language,
                    success=False,
                    error_message=f"Azure TTS Canceled: {cancellation_details.reason}. Detail: {cancellation_details.error_details}",
                )
            else:
                return TTSResult(
                    audio_data=np.array([], dtype=np.int16),
                    sample_rate=16000,
                    duration_seconds=0.0,
                    inference_time_seconds=time.perf_counter() - start_time,
                    real_time_factor=0.0,
                    provider="azure",
                    voice_id=self.voice_name,
                    language=language,
                    success=False,
                    error_message=f"Azure TTS Unhandled Result Reason: {result.reason}",
                )

        except Exception as e:
            return TTSResult(
                audio_data=np.array([], dtype=np.int16),
                sample_rate=16000,
                duration_seconds=0.0,
                inference_time_seconds=time.perf_counter() - start_time,
                real_time_factor=0.0,
                provider="azure",
                voice_id=self.voice_name,
                language=language,
                success=False,
                error_message=f"Azure TTS Exception: {str(e)}",
            )
