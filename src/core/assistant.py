"""MAYA AI Assistant Core Orchestrator and State Machine.

Coordinates:
- Audio Capture (Microphone + VAD)
- Speech Recognition (faster-whisper small int8)
- Language Routing (English, Hindi, Marathi)
- Command Dispatcher
- Hybrid TTS Synthesis (Azure Ava / Piper / Windows)
- Audio Playback & Barge-in Interruption
"""

from dataclasses import dataclass, field
from enum import Enum
import logging
from pathlib import Path
import time
from typing import Callable, Optional, Union
import numpy as np

from src.audio.capture import AudioCapture
from src.audio.player import AudioPlayer
from src.core.commands import CommandHandler, CommandResult
from src.core.conversation import ConversationManager
from src.core.llm_provider import GeminiLLMProvider, OfflineFallbackProvider
from src.language.router import LanguageRouter
from src.stt.whisper_engine import DEFAULT_INITIAL_PROMPT, WhisperEngine, _PROMPT_UNSET
from src.tts.base import TTSResult
from src.tts.dispatcher import HybridTTSDispatcher
from config.settings import GEMINI_API_KEY, STT_LANGUAGE_MODE, resolve_stt_language_mode

logger = logging.getLogger("MAYA.Core")


class AssistantState(str, Enum):
    """Formal states of the MAYA Assistant State Machine."""
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    RESPONDING = "RESPONDING"
    STOPPED = "STOPPED"


@dataclass
class InteractionResult:
    """Complete diagnostic trail of an end-to-end assistant interaction."""
    state: AssistantState
    transcribed_text: str
    detected_language: str
    language_probability: float
    command_type: str
    response_text: str
    tts_provider: str
    tts_voice: str
    tts_success: bool
    tts_duration_seconds: float
    should_exit: bool = False
    error_message: Optional[str] = None
    metrics: dict = field(default_factory=dict)


class MayaAssistant:
    """The central MAYA AI Assistant coordinator."""

    def __init__(
        self,
        stt_engine: Optional[WhisperEngine] = None,
        tts_dispatcher: Optional[HybridTTSDispatcher] = None,
        audio_player: Optional[AudioPlayer] = None,
        audio_capture: Optional[AudioCapture] = None,
        language_router: Optional[LanguageRouter] = None,
        command_handler: Optional[CommandHandler] = None,
        conversation_manager: Optional[ConversationManager] = None,
        initial_prompt: Optional[str] = DEFAULT_INITIAL_PROMPT,
        stt_initial_prompt: Union[str, None, object] = _PROMPT_UNSET,
        stt_language_mode: Optional[str] = None,
    ):
        self.router = language_router or LanguageRouter()
        self.stt = stt_engine or WhisperEngine()
        prompt = initial_prompt if stt_initial_prompt is _PROMPT_UNSET else stt_initial_prompt
        self.initial_prompt = prompt
        self.stt_initial_prompt = prompt
        self.stt_language_mode = resolve_stt_language_mode(stt_language_mode)
        self.tts = tts_dispatcher or HybridTTSDispatcher()
        self.player = audio_player or AudioPlayer()
        self.capture = audio_capture or AudioCapture()

        # Conversation Manager resolution
        if conversation_manager is not None:
            self.conversation = conversation_manager
        elif command_handler is not None and command_handler.conversation is not None:
            self.conversation = command_handler.conversation
        elif command_handler is not None:
            self.conversation = None
        else:
            if GEMINI_API_KEY:
                self.conversation = ConversationManager(provider=GeminiLLMProvider(api_key=GEMINI_API_KEY))
            else:
                self.conversation = ConversationManager(provider=OfflineFallbackProvider())

        if command_handler is not None:
            self.commands = command_handler
        else:
            self.commands = CommandHandler(self.router, conversation_manager=self.conversation)

        self._state = AssistantState.IDLE
        self._is_running = False

    def clear_history(self):
        """Clears conversational context in the active conversation manager."""
        if self.conversation:
            self.conversation.clear_history()

    @property
    def state(self) -> AssistantState:
        """Returns the current state of the assistant."""
        return self._state

    def set_state(self, new_state: AssistantState):
        """Thread-safe state transition logger."""
        prev = self._state
        self._state = new_state
        logger.debug(f"State transition: {prev.value} -> {new_state.value}")

    def initialize(self):
        """Pre-loads STT model weights into memory if not already loaded."""
        if not self.stt.is_loaded:
            logger.info("Initializing faster-whisper STT model...")
            self.stt.load_model()
            logger.info("STT model loaded successfully.")

    def get_effective_stt_language(self, language_hint: Optional[str] = None) -> Optional[str]:
        """Resolves the effective language parameter passed to Whisper STT.

        Resolution precedence:
        1. Caller-supplied per-call language_hint:
           - 'auto': Forces automatic Whisper detection across 99 languages -> returns None.
           - 'en', 'hi', 'mr' (or custom code): Passed directly to Whisper.
        2. Configured assistant stt_language_mode:
           - 'auto': Passes None to Whisper for full automatic language detection.
           - 'en', 'hi', 'mr': Passed directly to Whisper as the target language.

        Returns:
          Language code ('en', 'hi', 'mr') or None (for automatic detection).
        """
        if language_hint is not None:
            hint = language_hint.strip().lower()
            if hint == "auto":
                return None
            return hint

        if self.stt_language_mode == "auto":
            return None
        return self.stt_language_mode

    def process_text_input(
        self,
        text: str,
        language: str = "en",
        play_audio: bool = True,
    ) -> InteractionResult:
        """Processes a text prompt through the command and TTS pipeline.

        Useful for test harnesses and terminal chat mode.
        """
        self.set_state(AssistantState.TRANSCRIBING)
        norm_lang = self.router.normalize_language_code(language)

        # 1. Dispatch command
        cmd_result = self.commands.handle_command(
            text=text,
            detected_language=norm_lang,
            online_tts_available=self.tts.azure.is_available("en"),
            offline_languages=self.tts.supported_languages(),
        )

        if cmd_result.should_stop_audio:
            self.player.stop()

        # 2. Synthesize & Play Response
        self.set_state(AssistantState.RESPONDING)
        tts_res: Optional[TTSResult] = None

        if cmd_result.response_text:
            tts_res = self._synthesize_and_play(
                cmd_result.response_text,
                language=norm_lang,
                play_audio=play_audio,
            )

        self.set_state(AssistantState.IDLE)

        return InteractionResult(
            state=self._state,
            transcribed_text=text,
            detected_language=norm_lang,
            language_probability=1.0,
            command_type=cmd_result.command_type,
            response_text=cmd_result.response_text,
            tts_provider=tts_res.provider if tts_res else "none",
            tts_voice=tts_res.voice_id if tts_res else "none",
            tts_success=tts_res.success if tts_res else False,
            tts_duration_seconds=tts_res.duration_seconds if tts_res else 0.0,
            should_exit=cmd_result.should_exit,
            error_message=tts_res.error_message if tts_res and not tts_res.success else None,
        )

    def process_audio(
        self,
        audio_data: Union[Path, str, np.ndarray],
        language_hint: Optional[str] = None,
        play_audio: bool = True,
        initial_prompt: Union[str, None, object] = _PROMPT_UNSET,
    ) -> InteractionResult:
        """Processes an audio buffer or audio file through STT -> Command -> TTS -> Playback."""
        # Prevent processing empty audio buffer
        if isinstance(audio_data, np.ndarray) and len(audio_data) == 0:
            logger.info("Empty audio buffer received (silence).")
            self.set_state(AssistantState.IDLE)
            return InteractionResult(
                state=AssistantState.IDLE,
                transcribed_text="",
                detected_language="none",
                language_probability=0.0,
                command_type="EMPTY",
                response_text="",
                tts_provider="none",
                tts_voice="none",
                tts_success=False,
                tts_duration_seconds=0.0,
                error_message="Empty audio input.",
            )

        # 1. Transcribe
        self.set_state(AssistantState.TRANSCRIBING)
        prompt_to_use = self.initial_prompt if initial_prompt is _PROMPT_UNSET else initial_prompt
        effective_language = self.get_effective_stt_language(language_hint)
        stt_result = self.stt.transcribe(
            audio=audio_data,
            language=effective_language,
            beam_size=5,
            initial_prompt=prompt_to_use,
            vad_filter=True,
        )

        user_text = stt_result.text.strip()
        detected_lang = self.router.normalize_language_code(stt_result.language)

        if not user_text:
            logger.info("STT returned empty transcript.")
            self.set_state(AssistantState.IDLE)
            return InteractionResult(
                state=AssistantState.IDLE,
                transcribed_text="",
                detected_language=detected_lang,
                language_probability=stt_result.language_probability,
                command_type="EMPTY",
                response_text="",
                tts_provider="none",
                tts_voice="none",
                tts_success=False,
                tts_duration_seconds=0.0,
                error_message="No intelligible speech transcribed.",
            )

        logger.info(f"User ({detected_lang}, {stt_result.language_probability:.1%}): \"{user_text}\"")

        # 2. Command Processing
        cmd_result = self.commands.handle_command(
            text=user_text,
            detected_language=detected_lang,
            online_tts_available=self.tts.azure.is_available("en"),
            offline_languages=self.tts.supported_languages(),
        )

        if cmd_result.should_stop_audio:
            self.player.stop()

        # 3. Response Generation (TTS & Playback)
        self.set_state(AssistantState.RESPONDING)
        tts_res: Optional[TTSResult] = None

        if cmd_result.response_text:
            tts_res = self._synthesize_and_play(
                cmd_result.response_text,
                language=detected_lang,
                play_audio=play_audio,
            )

        self.set_state(AssistantState.IDLE)

        return InteractionResult(
            state=self._state,
            transcribed_text=user_text,
            detected_language=detected_lang,
            language_probability=stt_result.language_probability,
            command_type=cmd_result.command_type,
            response_text=cmd_result.response_text,
            tts_provider=tts_res.provider if tts_res else "none",
            tts_voice=tts_res.voice_id if tts_res else "none",
            tts_success=tts_res.success if tts_res else False,
            tts_duration_seconds=tts_res.duration_seconds if tts_res else 0.0,
            should_exit=cmd_result.should_exit,
            error_message=tts_res.error_message if tts_res and not tts_res.success else None,
            metrics={
                "stt_duration": stt_result.duration_seconds,
                "stt_infer_time": stt_result.inference_time_seconds,
                "stt_rtf": stt_result.real_time_factor,
                "tts_infer_time": tts_res.inference_time_seconds if tts_res else 0.0,
                "initial_prompt": prompt_to_use,
                "stt_language_mode": self.stt_language_mode,
                "stt_effective_language": effective_language,
            },
        )

    def _synthesize_and_play(
        self,
        text: str,
        language: str,
        play_audio: bool = True,
    ) -> TTSResult:
        """Helper to synthesize text via HybridTTSDispatcher and play the audio."""
        logger.info(f"MAYA ({language}): \"{text}\"")
        tts_res = self.tts.synthesize(text, language=language)

        if tts_res.success and play_audio and len(tts_res.audio_data) > 0:
            # Ensure microphone capture is paused while audio plays
            self.player.play(
                tts_res.audio_data,
                sample_rate=tts_res.sample_rate,
                block=True,
            )
        elif not tts_res.success:
            logger.warning(f"TTS synthesis failed or unavailable: {tts_res.error_message}")
            # If Marathi TTS is unavailable, output diagnostic speech in English
            if language == "mr":
                diag_text = self.router.get_localized_marathi_tts_diagnostic()
                logger.info(f"Fallback diagnostic audio (en): \"{diag_text}\"")
                diag_res = self.tts.synthesize(diag_text, language="en")
                if diag_res.success and play_audio:
                    self.player.play(diag_res.audio_data, sample_rate=diag_res.sample_rate, block=True)

        return tts_res

    def listen_and_respond(
        self,
        max_listen_duration: float = 8.0,
        play_audio: bool = True,
        initial_prompt: Union[str, None, object] = _PROMPT_UNSET,
        language_hint: Optional[str] = None,
    ) -> InteractionResult:
        """Performs one complete live voice cycle: Mic -> VAD -> STT -> Command -> TTS -> Playback."""
        # Ensure any previous playback is fully stopped before opening microphone
        self.player.stop()

        self.set_state(AssistantState.LISTENING)
        logger.info("Listening on microphone for speech...")

        audio_data = self.capture.record_speech_with_vad(max_duration=max_listen_duration)

        return self.process_audio(
            audio_data,
            language_hint=language_hint,
            play_audio=play_audio,
            initial_prompt=initial_prompt,
        )

    def run_voice_loop(
        self,
        max_interactions: Optional[int] = None,
        prompt_before_listening: bool = True,
    ):
        """Runs the interactive assistant loop until exit command or user interrupt."""
        self._is_running = True
        self.initialize()
        interactions_count = 0

        logger.info("=" * 60)
        logger.info("MAYA ASSISTANT ACTIVE — SPEAK INTO MICROPHONE")
        logger.info("Supported: Greetings, Time, Date, Status, Help, Exit")
        logger.info("=" * 60)

        # Initial startup greeting
        greeting = self.router.get_localized_greeting("en")
        self._synthesize_and_play(greeting, language="en", play_audio=True)

        try:
            while self._is_running:
                if max_interactions is not None and interactions_count >= max_interactions:
                    break

                if prompt_before_listening:
                    input("\n[Press ENTER to speak into the microphone (or Ctrl+C to quit)]... ")

                res = self.listen_and_respond(play_audio=True)
                interactions_count += 1

                if res.should_exit:
                    logger.info("Exit command received. Shutting down MAYA.")
                    break

        except KeyboardInterrupt:
            logger.info("\nUser interrupt (Ctrl+C). Shutting down MAYA cleanly.")
        finally:
            self.shutdown()

    def shutdown(self):
        """Performs clean shutdown and stops active audio streams."""
        self._is_running = False
        self.player.stop()
        self.set_state(AssistantState.STOPPED)
        logger.info("MAYA assistant shut down cleanly.")
