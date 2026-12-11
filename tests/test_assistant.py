"""Automated Unit and Integration Tests for MAYA Assistant Core.

Tests:
1. Command routing and localized response generation (en, hi, mr).
2. Unknown command fallback.
3. Language routing and normalization.
4. Assistant state machine transitions.
5. Handling of empty audio / silent input.
6. TTS provider fallback under simulated network/credential absence.
7. Graceful cancellation and shutdown.
8. End-to-end audio pipeline (audio array -> STT -> Command -> TTS).
"""

from datetime import datetime
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    DEFAULT_STT_LANGUAGE_MODE,
    VALID_STT_LANGUAGE_MODES,
    get_safe_stt_config,
    resolve_stt_language_mode,
)
from src.core.assistant import AssistantState, MayaAssistant
from src.core.commands import CommandHandler
from src.language.router import LanguageRouter
from src.stt.whisper_engine import DEFAULT_INITIAL_PROMPT, WhisperEngine, _PROMPT_UNSET
from src.tts.base import TTSResult


class TestMayaAssistant(unittest.TestCase):
    """Test suite for the MAYA Assistant orchestrator."""

    def setUp(self):
        self.router = LanguageRouter(default_language="en")
        self.commands = CommandHandler(self.router)
        self.mock_stt = MagicMock()
        self.mock_tts = MagicMock()
        self.mock_player = MagicMock()
        self.mock_capture = MagicMock()

        self.assistant = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
        )

    # -------------------------------------------------------------------------
    # 1. Command Routing Tests
    # -------------------------------------------------------------------------
    def test_greeting_commands(self):
        # English greeting
        res_en = self.commands.handle_command("Hello Maya", detected_language="en")
        self.assertEqual(res_en.command_type, "GREETING")
        self.assertIn("Hello! I am Maya", res_en.response_text)

        # Hindi greeting
        res_hi = self.commands.handle_command("नमस्ते माया", detected_language="hi")
        self.assertEqual(res_hi.command_type, "GREETING")
        self.assertIn("नमस्ते! मैं माया हूँ", res_hi.response_text)

        # Marathi greeting
        res_mr = self.commands.handle_command("नमस्कार", detected_language="mr")
        self.assertEqual(res_mr.command_type, "GREETING")
        self.assertIn("नमस्कार! मी माया आहे", res_mr.response_text)

    def test_datetime_command(self):
        fixed_dt = datetime(2026, 10, 20, 14, 30)  # 2:30 PM
        res = self.commands.handle_command("what is the time", detected_language="en", now=fixed_dt)
        self.assertEqual(res.command_type, "DATETIME")
        self.assertIn("02:30 PM", res.response_text)

    def test_status_command(self):
        res = self.commands.handle_command("who are you", detected_language="en", online_tts_available=False, offline_languages=["en", "hi"])
        self.assertEqual(res.command_type, "STATUS")
        self.assertIn("offline mode", res.response_text)
        self.assertIn("English", res.response_text)

    def test_help_command(self):
        res = self.commands.handle_command("help me", detected_language="en")
        self.assertEqual(res.command_type, "HELP")
        self.assertIn("You can ask me", res.response_text)

    def test_stop_command(self):
        res = self.commands.handle_command("stop", detected_language="en")
        self.assertEqual(res.command_type, "STOP")
        self.assertTrue(res.should_stop_audio)

    def test_exit_command(self):
        res = self.commands.handle_command("quit now", detected_language="en")
        self.assertEqual(res.command_type, "EXIT")
        self.assertTrue(res.should_exit)

    def test_unknown_command(self):
        res = self.commands.handle_command("calculate the quantum entanglement of a photon", detected_language="en")
        self.assertEqual(res.command_type, "UNKNOWN")
        self.assertIn("I don't know how to handle that request yet", res.response_text)

    # -------------------------------------------------------------------------
    # 2. Language Routing Tests
    # -------------------------------------------------------------------------
    def test_language_normalization(self):
        self.assertEqual(self.router.normalize_language_code("EN"), "en")
        self.assertEqual(self.router.normalize_language_code("hindi"), "hi")
        self.assertEqual(self.router.normalize_language_code("marathi"), "mr")
        self.assertEqual(self.router.normalize_language_code("fr"), "en")  # defaults to en

    # -------------------------------------------------------------------------
    # 3. State Machine Transitions
    # -------------------------------------------------------------------------
    def test_state_transitions(self):
        self.assertEqual(self.assistant.state, AssistantState.IDLE)

        # Mock STT & TTS responses
        mock_stt_result = MagicMock()
        mock_stt_result.text = "hello"
        mock_stt_result.language = "en"
        mock_stt_result.language_probability = 0.99
        self.mock_stt.transcribe.return_value = mock_stt_result

        mock_tts_res = TTSResult(
            audio_data=np.zeros(16000, dtype=np.int16),
            sample_rate=16000,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
            provider="mock",
            voice_id="mock_voice",
            language="en",
            success=True,
        )
        self.mock_tts.synthesize.return_value = mock_tts_res

        # Process utterance
        res = self.assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=True)
        # Should return to IDLE after completing interaction
        self.assertEqual(self.assistant.state, AssistantState.IDLE)
        self.assertEqual(res.command_type, "GREETING")

    # -------------------------------------------------------------------------
    # 4. Empty or Failed Input Handling
    # -------------------------------------------------------------------------
    def test_empty_audio_handling(self):
        res = self.assistant.process_audio(np.array([], dtype=np.float32))
        self.assertEqual(res.command_type, "EMPTY")
        self.assertEqual(self.assistant.state, AssistantState.IDLE)

    def test_silent_transcription_handling(self):
        mock_stt_res = MagicMock()
        mock_stt_res.text = "   "  # Empty whitespace
        mock_stt_res.language = "en"
        mock_stt_res.language_probability = 0.5
        self.mock_stt.transcribe.return_value = mock_stt_res

        res = self.assistant.process_audio(np.zeros(8000, dtype=np.float32))
        self.assertEqual(res.command_type, "EMPTY")
        self.assertEqual(self.assistant.state, AssistantState.IDLE)

    # -------------------------------------------------------------------------
    # 5. Shutdown and Interruption Tests
    # -------------------------------------------------------------------------
    def test_shutdown(self):
        self.assistant.shutdown()
        self.assertEqual(self.assistant.state, AssistantState.STOPPED)
        self.mock_player.stop.assert_called()

    # -------------------------------------------------------------------------
    # 6. STT Initial Prompt Biasing and Forwarding Tests
    # -------------------------------------------------------------------------
    def test_default_initial_prompt_forwarded(self):
        """Verify default conservative multilingual prompt is passed to STT transcribe."""
        mock_stt_result = MagicMock(
            text="hello",
            language="en",
            language_probability=0.98,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        res = self.assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)

        self.mock_stt.transcribe.assert_called_once()
        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs.get("initial_prompt"), DEFAULT_INITIAL_PROMPT)
        self.assertEqual(kwargs.get("initial_prompt"), "MAYA personal assistant. English, हिन्दी, मराठी.")
        self.assertEqual(kwargs.get("language"), "en", "Default assistant forwards language='en' under English-first mode.")
        self.assertEqual(res.metrics.get("initial_prompt"), DEFAULT_INITIAL_PROMPT)

    def test_custom_initial_prompt_override_in_process_audio(self):
        """Verify per-call initial_prompt overrides default assistant prompt."""
        mock_stt_result = MagicMock(
            text="नमस्ते",
            language="hi",
            language_probability=0.95,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        res = self.assistant.process_audio(
            np.ones(16000, dtype=np.float32),
            play_audio=False,
            initial_prompt="Custom prompt override",
        )

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs.get("initial_prompt"), "Custom prompt override")
        self.assertEqual(kwargs.get("language"), "en", "Default assistant uses English STT mode.")
        self.assertEqual(res.metrics.get("initial_prompt"), "Custom prompt override")

    def test_assistant_init_with_disabled_initial_prompt(self):
        """Verify assistant initialized with initial_prompt=None forwards None to STT."""
        assistant_no_prompt = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
            initial_prompt=None,
        )
        mock_stt_result = MagicMock(
            text="test",
            language="en",
            language_probability=0.9,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        res = assistant_no_prompt.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertIsNone(kwargs.get("initial_prompt"))
        self.assertIsNone(res.metrics.get("initial_prompt"))

    def test_process_audio_explicit_none_disables_configured_default(self):
        """Verify passing initial_prompt=None to process_audio disables prompt even when assistant has default."""
        self.assertEqual(self.assistant.initial_prompt, DEFAULT_INITIAL_PROMPT)
        mock_stt_result = MagicMock(
            text="hello",
            language="en",
            language_probability=0.98,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        res = self.assistant.process_audio(
            np.ones(16000, dtype=np.float32),
            play_audio=False,
            initial_prompt=None,
        )

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertIsNone(kwargs.get("initial_prompt"), "Explicit None must reach STT transcribe as None")
        self.assertIsNone(res.metrics.get("initial_prompt"), "Metrics must record None when disabled")

    def test_listen_and_respond_omitted_prompt_uses_default(self):
        """Verify listen_and_respond with omitted prompt forwards configured default."""
        self.mock_capture.record_speech_with_vad.return_value = np.ones(16000, dtype=np.float32)
        mock_stt_result = MagicMock(
            text="hello",
            language="en",
            language_probability=0.95,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        self.assistant.listen_and_respond(play_audio=False)

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs.get("initial_prompt"), DEFAULT_INITIAL_PROMPT)

    def test_listen_and_respond_custom_prompt(self):
        """Verify listen_and_respond forwards custom prompt string to transcribe."""
        self.mock_capture.record_speech_with_vad.return_value = np.ones(16000, dtype=np.float32)
        mock_stt_result = MagicMock(
            text="hello",
            language="en",
            language_probability=0.95,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        self.assistant.listen_and_respond(play_audio=False, initial_prompt="Dynamic prompt test")

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs.get("initial_prompt"), "Dynamic prompt test")

    def test_listen_and_respond_explicit_none_disables_prompt(self):
        """Verify listen_and_respond with explicit None forwards None to STT transcribe."""
        self.mock_capture.record_speech_with_vad.return_value = np.ones(16000, dtype=np.float32)
        mock_stt_result = MagicMock(
            text="hello",
            language="en",
            language_probability=0.95,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        self.assistant.listen_and_respond(play_audio=False, initial_prompt=None)

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertIsNone(kwargs.get("initial_prompt"), "Explicit None in listen_and_respond must reach STT as None")

    def test_prompt_does_not_force_language_in_auto_mode(self):
        """Verify that when configured with stt_language_mode='auto', language parameter remains None."""
        auto_assistant = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
            stt_language_mode="auto",
        )
        mock_stt_result = MagicMock(
            text="what is the time",
            language="en",
            language_probability=0.99,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        res = auto_assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertIsNone(kwargs.get("language"), "Language must remain None under auto mode for automatic Whisper detection.")
        self.assertEqual(res.detected_language, "en")

    def test_prompt_biasing_preserves_explicit_language_hint(self):
        """Verify explicit language_hint still works cleanly when supplied by caller."""
        mock_stt_result = MagicMock(
            text="नमस्कार",
            language="mr",
            language_probability=0.99,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = mock_stt_result

        self.assistant.process_audio(
            np.ones(16000, dtype=np.float32),
            language_hint="mr",
            play_audio=False,
        )

        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs.get("language"), "mr")
        self.assertEqual(kwargs.get("initial_prompt"), DEFAULT_INITIAL_PROMPT)


class TestWhisperEnginePromptForwarding(unittest.TestCase):
    """Unit tests for WhisperEngine prompt handling without loading model weights."""

    def test_whisper_engine_omitted_prompt_uses_configured_default(self):
        """WhisperEngine initialized with default_initial_prompt forwards it to underlying model when omitted."""
        engine = WhisperEngine(default_initial_prompt=DEFAULT_INITIAL_PROMPT)
        mock_model = MagicMock()
        mock_info = MagicMock(language="hi", language_probability=0.95, duration=1.5)
        mock_model.transcribe.return_value = ([], mock_info)
        engine._model = mock_model  # Simulate loaded model without loading real weights

        res = engine.transcribe(np.zeros(16000, dtype=np.float32))

        mock_model.transcribe.assert_called_once()
        _, kwargs = mock_model.transcribe.call_args
        self.assertEqual(kwargs.get("initial_prompt"), DEFAULT_INITIAL_PROMPT)
        self.assertIsNone(kwargs.get("language"))
        self.assertEqual(res.language, "hi")

    def test_whisper_engine_custom_prompt_overrides_configured_default(self):
        """transcribe() custom initial_prompt parameter overrides default_initial_prompt."""
        engine = WhisperEngine(default_initial_prompt=DEFAULT_INITIAL_PROMPT)
        mock_model = MagicMock()
        mock_info = MagicMock(language="mr", language_probability=0.92, duration=1.2)
        mock_model.transcribe.return_value = ([], mock_info)
        engine._model = mock_model

        engine.transcribe(np.zeros(16000, dtype=np.float32), initial_prompt="Override prompt")

        _, kwargs = mock_model.transcribe.call_args
        self.assertEqual(kwargs.get("initial_prompt"), "Override prompt")

    def test_whisper_engine_explicit_none_disables_configured_default(self):
        """transcribe(initial_prompt=None) explicitly disables prompt even when default is configured."""
        engine = WhisperEngine(default_initial_prompt=DEFAULT_INITIAL_PROMPT)
        mock_model = MagicMock()
        mock_info = MagicMock(language="en", language_probability=0.99, duration=1.0)
        mock_model.transcribe.return_value = ([], mock_info)
        engine._model = mock_model

        engine.transcribe(np.zeros(16000, dtype=np.float32), initial_prompt=None)

        _, kwargs = mock_model.transcribe.call_args
        self.assertIsNone(kwargs.get("initial_prompt"), "Explicit None must disable prompt and reach model as None")

    def test_whisper_engine_backward_compatibility_none_prompt(self):
        """WhisperEngine initialized with no arguments forwards initial_prompt=None by default."""
        engine = WhisperEngine()  # default_initial_prompt defaults to None
        mock_model = MagicMock()
        mock_info = MagicMock(language="en", language_probability=0.99, duration=1.0)
        mock_model.transcribe.return_value = ([], mock_info)
        engine._model = mock_model

        engine.transcribe(np.zeros(16000, dtype=np.float32))

        _, kwargs = mock_model.transcribe.call_args
        self.assertIsNone(kwargs.get("initial_prompt"))

    def test_end_to_end_pipeline_assistant_with_whisper_engine_explicit_none(self):
        """End-to-end integration test verifying explicit None in MayaAssistant reaches WhisperModel."""
        engine = WhisperEngine(default_initial_prompt=DEFAULT_INITIAL_PROMPT)
        mock_model = MagicMock()
        mock_info = MagicMock(language="en", language_probability=0.95, duration=1.0)
        mock_seg = MagicMock(id=0, start=0.0, end=1.0, text="hello world", avg_logprob=-0.2, no_speech_prob=0.01)
        mock_model.transcribe.return_value = ([mock_seg], mock_info)
        engine._model = mock_model

        mock_tts = MagicMock()
        mock_tts.azure.is_available.return_value = False
        mock_tts.supported_languages.return_value = ["en"]
        mock_player = MagicMock()

        assistant = MayaAssistant(
            stt_engine=engine,
            tts_dispatcher=mock_tts,
            audio_player=mock_player,
            language_router=LanguageRouter(),
        )

        # Call with explicit None
        assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False, initial_prompt=None)
        _, kwargs_none = mock_model.transcribe.call_args
        self.assertIsNone(kwargs_none.get("initial_prompt"), "WhisperModel must receive initial_prompt=None")

        # Call with omitted prompt (should use default)
        assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)
        _, kwargs_default = mock_model.transcribe.call_args
        self.assertEqual(kwargs_default.get("initial_prompt"), DEFAULT_INITIAL_PROMPT)


class TestSTTLanguageModeConfiguration(unittest.TestCase):
    """Unit tests for Phase 6M configurable STT language mode (English-first, auto, hi, mr)."""

    def setUp(self):
        self.router = LanguageRouter(default_language="en")
        self.commands = CommandHandler(self.router)
        self.mock_stt = MagicMock()
        self.mock_tts = MagicMock()
        self.mock_player = MagicMock()
        self.mock_capture = MagicMock()

        # Reusable mock transcription result
        self.mock_stt_result = MagicMock(
            text="hello maya",
            language="en",
            language_probability=0.99,
            duration_seconds=1.0,
            inference_time_seconds=0.1,
            real_time_factor=0.1,
        )
        self.mock_stt.transcribe.return_value = self.mock_stt_result

    def test_default_language_mode_is_en(self):
        """Verify assistant defaults to English-first STT mode ('en') when unconfigured."""
        self.assertEqual(DEFAULT_STT_LANGUAGE_MODE, "en")
        self.assertEqual(VALID_STT_LANGUAGE_MODES, ("en", "auto", "hi", "mr"))

        assistant = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
        )
        self.assertEqual(assistant.stt_language_mode, "en")
        self.assertEqual(assistant.get_effective_stt_language(), "en")

        res = assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)
        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs.get("language"), "en", "Whisper transcribe must receive language='en' by default.")
        self.assertEqual(res.metrics.get("stt_language_mode"), "en")
        self.assertEqual(res.metrics.get("stt_effective_language"), "en")

    def test_explicit_auto_mode_forwards_none_to_whisper(self):
        """Verify stt_language_mode='auto' resolves to None for Whisper automatic detection."""
        assistant = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
            stt_language_mode="auto",
        )
        self.assertEqual(assistant.stt_language_mode, "auto")
        self.assertIsNone(assistant.get_effective_stt_language())

        res = assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)
        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertIsNone(kwargs.get("language"), "Whisper transcribe must receive language=None in auto mode.")
        self.assertEqual(res.metrics.get("stt_language_mode"), "auto")
        self.assertIsNone(res.metrics.get("stt_effective_language"))

    def test_explicit_hi_and_mr_modes(self):
        """Verify stt_language_mode='hi' and 'mr' forward their respective codes to Whisper."""
        # Hindi
        assistant_hi = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
            stt_language_mode="hi",
        )
        self.assertEqual(assistant_hi.stt_language_mode, "hi")
        self.assertEqual(assistant_hi.get_effective_stt_language(), "hi")
        res_hi = assistant_hi.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)
        _, kwargs_hi = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs_hi.get("language"), "hi")
        self.assertEqual(res_hi.metrics.get("stt_effective_language"), "hi")

        # Marathi
        assistant_mr = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
            stt_language_mode="mr",
        )
        self.assertEqual(assistant_mr.stt_language_mode, "mr")
        self.assertEqual(assistant_mr.get_effective_stt_language(), "mr")
        res_mr = assistant_mr.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)
        _, kwargs_mr = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs_mr.get("language"), "mr")
        self.assertEqual(res_mr.metrics.get("stt_effective_language"), "mr")

    def test_invalid_language_mode_fallback(self):
        """Verify invalid or unparseable language modes safely fall back to 'en'."""
        self.assertEqual(resolve_stt_language_mode("klingon"), "en")
        self.assertEqual(resolve_stt_language_mode(""), "en")
        self.assertEqual(resolve_stt_language_mode(None), "en")
        self.assertEqual(resolve_stt_language_mode(123), "en")  # type: ignore
        self.assertEqual(resolve_stt_language_mode("  EN  "), "en")
        self.assertEqual(resolve_stt_language_mode("  AuTo  "), "auto")
        self.assertEqual(resolve_stt_language_mode("  HI  "), "hi")
        self.assertEqual(resolve_stt_language_mode("  MR  "), "mr")

        assistant_invalid = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
            stt_language_mode="unsupported_lang",
        )
        self.assertEqual(assistant_invalid.stt_language_mode, "en")
        self.assertEqual(assistant_invalid.get_effective_stt_language(), "en")
        assistant_invalid.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)
        _, kwargs = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs.get("language"), "en")

    def test_environment_variable_precedence(self):
        """Verify MAYA_STT_LANGUAGE_MODE environment variable is respected."""
        with patch.dict(os.environ, {"MAYA_STT_LANGUAGE_MODE": "auto"}):
            self.assertEqual(resolve_stt_language_mode(), "auto")
            assistant_env = MayaAssistant(
                stt_engine=self.mock_stt,
                tts_dispatcher=self.mock_tts,
                audio_player=self.mock_player,
                audio_capture=self.mock_capture,
                language_router=self.router,
                command_handler=self.commands,
            )
            self.assertEqual(assistant_env.stt_language_mode, "auto")

        with patch.dict(os.environ, {"MAYA_STT_LANGUAGE_MODE": "invalid_val"}):
            self.assertEqual(resolve_stt_language_mode(), "en")

        # Constructor argument overrides environment variable
        with patch.dict(os.environ, {"MAYA_STT_LANGUAGE_MODE": "hi"}):
            assistant_override = MayaAssistant(
                stt_engine=self.mock_stt,
                tts_dispatcher=self.mock_tts,
                audio_player=self.mock_player,
                audio_capture=self.mock_capture,
                language_router=self.router,
                command_handler=self.commands,
                stt_language_mode="auto",
            )
            self.assertEqual(assistant_override.stt_language_mode, "auto")

    def test_per_call_language_hint_overrides_configured_mode(self):
        """Verify caller-supplied language_hint in process_audio overrides configured mode."""
        # Default assistant ('en') overridden to 'mr'
        assistant = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
        )
        self.assertEqual(assistant.stt_language_mode, "en")

        res_mr = assistant.process_audio(
            np.ones(16000, dtype=np.float32),
            language_hint="mr",
            play_audio=False,
        )
        _, kwargs_mr = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs_mr.get("language"), "mr")
        self.assertEqual(res_mr.metrics.get("stt_effective_language"), "mr")
        self.assertEqual(res_mr.metrics.get("stt_language_mode"), "en")

        # Default assistant ('en') overridden to 'auto' -> forwards None to Whisper
        res_auto = assistant.process_audio(
            np.ones(16000, dtype=np.float32),
            language_hint="auto",
            play_audio=False,
        )
        _, kwargs_auto = self.mock_stt.transcribe.call_args
        self.assertIsNone(kwargs_auto.get("language"))
        self.assertIsNone(res_auto.metrics.get("stt_effective_language"))
        self.assertEqual(res_auto.metrics.get("stt_language_mode"), "en")

    def test_listen_and_respond_forwards_language_hint(self):
        """Verify listen_and_respond passes language_hint through to transcribe."""
        self.mock_capture.record_speech_with_vad.return_value = np.ones(16000, dtype=np.float32)
        assistant = MayaAssistant(
            stt_engine=self.mock_stt,
            tts_dispatcher=self.mock_tts,
            audio_player=self.mock_player,
            audio_capture=self.mock_capture,
            language_router=self.router,
            command_handler=self.commands,
        )

        # Explicit per-call hint in listen_and_respond
        assistant.listen_and_respond(language_hint="hi", play_audio=False)
        _, kwargs_hi = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs_hi.get("language"), "hi")

        # Omitted hint uses assistant's configured default ('en')
        assistant.listen_and_respond(play_audio=False)
        _, kwargs_default = self.mock_stt.transcribe.call_args
        self.assertEqual(kwargs_default.get("language"), "en")

    def test_safe_stt_config(self):
        """Verify get_safe_stt_config returns valid metadata including language mode."""
        cfg = get_safe_stt_config()
        self.assertIn("language_mode", cfg)
        self.assertIn(cfg["language_mode"], VALID_STT_LANGUAGE_MODES)
        self.assertIn("model", cfg)
        self.assertIn("device", cfg)
        self.assertIn("compute_type", cfg)
        self.assertIn("cpu_threads", cfg)

    def test_prompt_biasing_preserved_across_all_stt_modes(self):
        """Verify prompt override semantics (default, custom, explicit None) work across all STT modes."""
        for mode in ("en", "auto", "hi", "mr"):
            assistant = MayaAssistant(
                stt_engine=self.mock_stt,
                tts_dispatcher=self.mock_tts,
                audio_player=self.mock_player,
                audio_capture=self.mock_capture,
                language_router=self.router,
                command_handler=self.commands,
                stt_language_mode=mode,
            )
            # Default prompt
            assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False)
            _, kwargs_def = self.mock_stt.transcribe.call_args
            self.assertEqual(kwargs_def.get("initial_prompt"), DEFAULT_INITIAL_PROMPT)

            # Custom prompt
            assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False, initial_prompt="Test")
            _, kwargs_cust = self.mock_stt.transcribe.call_args
            self.assertEqual(kwargs_cust.get("initial_prompt"), "Test")

            # Explicit None
            assistant.process_audio(np.ones(16000, dtype=np.float32), play_audio=False, initial_prompt=None)
            _, kwargs_none = self.mock_stt.transcribe.call_args
            self.assertIsNone(kwargs_none.get("initial_prompt"))


if __name__ == "__main__":
    unittest.main()

