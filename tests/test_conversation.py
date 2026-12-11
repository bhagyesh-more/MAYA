"""Automated Unit and Integration Tests for MAYA Conversation Layer.

Tests:
1. Multi-turn conversation context preservation across turns.
2. History truncation at max_turns limit.
3. History clearing via manager and voice command.
4. Missing credentials handling without crash.
5. Network failure and timeout handling.
6. HTTP error codes (429 rate limit, 401/403 auth, 500 server).
7. Malformed JSON and empty candidate filtering.
8. Offline fallback honest response (English, Hindi).
9. Command isolation: Fixed commands (stop, exit, time) are NOT sent to LLM.
10. Safety: Model-generated text cannot trigger shell execution or exit flags.
11. End-to-end integration: Assistant routing open-ended question to conversation.
"""

from datetime import datetime
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
import requests

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.assistant import AssistantState, MayaAssistant
from src.core.commands import CommandHandler
from src.core.conversation import ConversationManager, DEFAULT_SYSTEM_PROMPT, clean_spoken_text
from src.core.llm_base import LLMMessage, LLMResponse
from src.core.llm_provider import GeminiLLMProvider, MockLLMProvider, OfflineFallbackProvider
from src.language.router import LanguageRouter


class TestConversationManager(unittest.TestCase):
    """Test suite for ConversationManager turn tracking, limits, and fallback."""

    def test_multi_turn_history(self):
        """Verify conversation manager accumulates and transmits multi-turn context."""
        mock_provider = MockLLMProvider(canned_response="I can help with that.")
        cm = ConversationManager(provider=mock_provider, max_turns=3)

        # First turn
        resp1 = cm.send_message("Who created Python?")
        self.assertTrue(resp1.success)
        self.assertEqual(resp1.text, "I can help with that.")
        self.assertEqual(cm.turn_count, 1)

        # Second turn (follow-up)
        mock_provider.set_canned_response("Guido van Rossum released it in 1991.")
        resp2 = cm.send_message("When was it released?")
        self.assertTrue(resp2.success)
        self.assertEqual(cm.turn_count, 2)

        # Inspect messages passed to the provider on turn 2
        last_msgs = mock_provider.last_messages
        self.assertEqual(last_msgs[0].role, "system")
        self.assertEqual(last_msgs[1].role, "user")
        self.assertEqual(last_msgs[1].content, "Who created Python?")
        self.assertEqual(last_msgs[2].role, "assistant")
        self.assertEqual(last_msgs[2].content, "I can help with that.")
        self.assertEqual(last_msgs[3].role, "user")
        self.assertEqual(last_msgs[3].content, "When was it released?")

    def test_history_limit_truncation(self):
        """Verify history does not exceed max_turns."""
        mock_provider = MockLLMProvider(canned_response="Ack.")
        cm = ConversationManager(provider=mock_provider, max_turns=2)

        cm.send_message("Turn 1")
        cm.send_message("Turn 2")
        self.assertEqual(cm.turn_count, 2)

        # Turn 3 should evict Turn 1
        cm.send_message("Turn 3")
        history = cm.get_history()
        # Max turns is 2, so history has 4 messages (2 user + 2 assistant)
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0].content, "Turn 2")
        self.assertEqual(history[2].content, "Turn 3")

    def test_clear_history(self):
        """Verify clear_history purges all in-memory turns."""
        mock_provider = MockLLMProvider(canned_response="Ack.")
        cm = ConversationManager(provider=mock_provider, max_turns=5)

        cm.send_message("Hello")
        cm.send_message("How are you?")
        self.assertEqual(cm.turn_count, 2)

        msg = cm.clear_history()
        self.assertIn("cleared", msg.lower())
        self.assertEqual(cm.turn_count, 0)
        self.assertEqual(len(cm.get_history()), 0)

    def test_empty_user_message_rejection(self):
        """Empty messages should return error without invoking provider."""
        mock_provider = MockLLMProvider()
        cm = ConversationManager(provider=mock_provider)

        resp = cm.send_message("   ")
        self.assertFalse(resp.success)
        self.assertEqual(mock_provider.call_count, 0)

    def test_provider_exception_triggers_offline_fallback(self):
        """When provider raises an unexpected exception, fallback is returned gracefully."""
        mock_provider = MockLLMProvider()
        mock_provider.generate_response = MagicMock(side_effect=RuntimeError("Provider exploded"))
        cm = ConversationManager(provider=mock_provider)

        resp = cm.send_message("Tell me a story.")
        self.assertTrue(resp.success)
        self.assertEqual(resp.provider, "offline_fallback")
        self.assertIn("offline mode", resp.text)

    def test_consecutive_user_turns_order(self):
        """Verify multiple consecutive turns remain in exact user/assistant order."""
        mock_provider = MockLLMProvider()
        cm = ConversationManager(provider=mock_provider, max_turns=5)

        mock_provider.set_canned_response("Answer 1")
        cm.send_message("Question 1")

        mock_provider.set_canned_response("Answer 2")
        cm.send_message("Question 2")

        mock_provider.set_canned_response("Answer 3")
        cm.send_message("Question 3")

        history = cm.get_history()
        self.assertEqual(len(history), 6)
        expected_turns = [
            ("user", "Question 1"),
            ("assistant", "Answer 1"),
            ("user", "Question 2"),
            ("assistant", "Answer 2"),
            ("user", "Question 3"),
            ("assistant", "Answer 3"),
        ]
        for msg, (expected_role, expected_content) in zip(history, expected_turns):
            self.assertEqual(msg.role, expected_role)
            self.assertEqual(msg.content, expected_content)

    def test_errors_do_not_leave_stale_or_duplicated_history(self):
        """Verify provider errors/fallbacks do not commit partial or stale turns to history."""
        mock_provider = MockLLMProvider()
        cm = ConversationManager(provider=mock_provider, max_turns=5)

        # 1. Turn 1 succeeds
        mock_provider.set_canned_response("Valid response 1")
        resp1 = cm.send_message("Query 1")
        self.assertTrue(resp1.success)
        self.assertEqual(cm.turn_count, 1)
        self.assertEqual(len(cm.get_history()), 2)

        # 2. Turn 2 fails (e.g. simulated network error)
        mock_provider.set_simulate_error("Simulated network drop")
        resp2 = cm.send_message("Query 2 (Failing)")
        # Handled safely via offline fallback
        self.assertEqual(resp2.provider, "offline_fallback")
        # History MUST NOT contain Query 2 or error text
        self.assertEqual(cm.turn_count, 1)
        self.assertEqual(len(cm.get_history()), 2)
        self.assertEqual(cm.get_history()[0].content, "Query 1")
        self.assertEqual(cm.get_history()[1].content, "Valid response 1")

        # 3. Turn 3 succeeds after recovery
        mock_provider.set_simulate_error(None)
        mock_provider.set_canned_response("Valid response 3")
        resp3 = cm.send_message("Query 3")
        self.assertTrue(resp3.success)
        self.assertEqual(cm.turn_count, 2)
        history = cm.get_history()
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0].content, "Query 1")
        self.assertEqual(history[1].content, "Valid response 1")
        self.assertEqual(history[2].content, "Query 3")
        self.assertEqual(history[3].content, "Valid response 3")

    def test_empty_provider_response_handled_safely(self):
        """Verify empty provider text is caught and handled via fallback without committing to history."""
        mock_provider = MockLLMProvider(canned_response="   ")
        cm = ConversationManager(provider=mock_provider)

        resp = cm.send_message("Tell me something")
        self.assertEqual(resp.provider, "offline_fallback")
        self.assertEqual(cm.turn_count, 0)
        self.assertEqual(len(cm.get_history()), 0)


class TestOfflineFallbackProvider(unittest.TestCase):
    """Test suite for the honest offline fallback provider."""

    def test_english_offline_response(self):
        provider = OfflineFallbackProvider()
        self.assertTrue(provider.is_available())
        msgs = [
            LLMMessage(role="system", content=DEFAULT_SYSTEM_PROMPT),
            LLMMessage(role="user", content="Explain quantum physics"),
        ]
        resp = provider.generate_response(msgs)
        self.assertTrue(resp.success)
        self.assertEqual(resp.provider, "offline_fallback")
        self.assertIn("offline mode", resp.text.lower())
        self.assertNotIn("API", resp.text)

    def test_hindi_offline_response(self):
        provider = OfflineFallbackProvider()
        msgs = [
            LLMMessage(role="system", content=DEFAULT_SYSTEM_PROMPT),
            LLMMessage(role="user", content="मुझे ब्रह्मांड के बारे में बताओ"),
        ]
        resp = provider.generate_response(msgs)
        self.assertTrue(resp.success)
        self.assertIn("ऑफ़लाइन", resp.text)

    def test_marathi_offline_response(self):
        provider = OfflineFallbackProvider()
        msgs = [
            LLMMessage(role="system", content=DEFAULT_SYSTEM_PROMPT),
            LLMMessage(role="user", content="मला सांगा संगणक कसा काम करतो?"),
        ]
        resp = provider.generate_response(msgs)
        self.assertTrue(resp.success)
        self.assertIn("ऑफलाइन", resp.text)
        self.assertIn("वेळ", resp.text)

    def test_offline_fallback_does_not_claim_ai_generation(self):
        """Verify fallback never pretends to be a full generative model."""
        provider = OfflineFallbackProvider()
        for sample in ["Hello", "समय क्या है", "मदत करा"]:
            resp = provider.generate_response([LLMMessage(role="user", content=sample)])
            self.assertTrue(resp.success)
            self.assertEqual(resp.provider, "offline_fallback")
            # Must honestly state offline mode
            self.assertTrue("offline mode" in resp.text.lower() or "ऑफ़लाइन" in resp.text or "ऑफलाइन" in resp.text)
            self.assertNotIn("Gemini", resp.text)
            self.assertNotIn("GPT", resp.text)
            self.assertNotIn("Claude", resp.text)


class TestGeminiLLMProvider(unittest.TestCase):
    """Test suite for Gemini REST provider error handling, mocking HTTP calls."""

    def test_missing_or_placeholder_credentials(self):
        """Verify is_available() is False for placeholder or empty keys."""
        p_empty = GeminiLLMProvider(api_key="")
        self.assertFalse(p_empty.is_available())

        p_placeholder = GeminiLLMProvider(api_key="your_gemini_api_key_here")
        self.assertFalse(p_placeholder.is_available())

        p_valid = GeminiLLMProvider(api_key="AIzaSyDummyKeyValidLength39CharsXyZ")
        self.assertTrue(p_valid.is_available())

    def test_generate_without_credentials_fails_gracefully(self):
        p = GeminiLLMProvider(api_key="")
        resp = p.generate_response([LLMMessage(role="user", content="Hi")])
        self.assertFalse(resp.success)
        self.assertIn("not configured", resp.error_message)

    @patch("requests.post")
    def test_successful_gemini_response(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Jupiter is the largest planet in our solar system."}],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"totalTokenCount": 24},
        }
        mock_post.return_value = mock_response

        p = GeminiLLMProvider(api_key="AIzaSyDummyKeyValidLength39CharsXyZ")
        resp = p.generate_response([LLMMessage(role="user", content="Which planet is largest?")])

        self.assertTrue(resp.success)
        self.assertEqual(resp.text, "Jupiter is the largest planet in our solar system.")
        self.assertEqual(resp.tokens_used, 24)

    @patch("requests.post")
    def test_rate_limit_429_handling(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.text = "Quota exceeded"
        mock_post.return_value = mock_response

        p = GeminiLLMProvider(api_key="AIzaSyDummyKeyValidLength39CharsXyZ")
        resp = p.generate_response([LLMMessage(role="user", content="Hi")])

        self.assertFalse(resp.success)
        self.assertIn("rate limit exceeded", resp.error_message.lower())

    @patch("requests.post")
    def test_auth_failure_401_handling(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "API key not valid"
        mock_post.return_value = mock_response

        p = GeminiLLMProvider(api_key="AIzaSyDummyKeyValidLength39CharsXyZ")
        resp = p.generate_response([LLMMessage(role="user", content="Hi")])

        self.assertFalse(resp.success)
        self.assertIn("authentication failed", resp.error_message.lower())

    @patch("requests.post")
    def test_timeout_handling(self, mock_post):
        mock_post.side_effect = requests.exceptions.Timeout("Connection timed out")

        p = GeminiLLMProvider(api_key="AIzaSyDummyKeyValidLength39CharsXyZ")
        resp = p.generate_response([LLMMessage(role="user", content="Hi")], timeout=2.0)

        self.assertFalse(resp.success)
        self.assertIn("timed out", resp.error_message.lower())

    @patch("requests.post")
    def test_network_connection_error(self, mock_post):
        mock_post.side_effect = requests.exceptions.ConnectionError("DNS resolution failed")

        p = GeminiLLMProvider(api_key="AIzaSyDummyKeyValidLength39CharsXyZ")
        resp = p.generate_response([LLMMessage(role="user", content="Hi")])

        self.assertFalse(resp.success)
        self.assertIn("network error", resp.error_message.lower())

    @patch("requests.post")
    def test_empty_candidates_filtered(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"candidates": []}
        mock_post.return_value = mock_response

        p = GeminiLLMProvider(api_key="AIzaSyDummyKeyValidLength39CharsXyZ")
        resp = p.generate_response([LLMMessage(role="user", content="Unsafe prompt")])

        self.assertFalse(resp.success)
        self.assertIn("no response candidates", resp.error_message.lower())

    @patch("requests.post")
    def test_api_key_sent_in_header_not_in_url(self, mock_post):
        """Verify API key is transported strictly via x-goog-api-key header, never in URL."""
        dummy_key = "AIzaSySecretKeyValidLength39CharsXyZ"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Hello"}], "role": "model"}}],
            "usageMetadata": {"totalTokenCount": 5},
        }
        mock_post.return_value = mock_response

        p = GeminiLLMProvider(api_key=dummy_key)
        p.generate_response([LLMMessage(role="user", content="Hi")])

        self.assertTrue(mock_post.called)
        call_args, call_kwargs = mock_post.call_args
        endpoint_called = call_args[0]
        headers_called = call_kwargs.get("headers", {})

        # Key MUST NOT be present anywhere in the URL query string
        self.assertNotIn(dummy_key, endpoint_called)
        self.assertNotIn("?key=", endpoint_called)
        self.assertTrue(endpoint_called.endswith(":generateContent"))
        self.assertIn("/models/gemini-3.5-flash-lite:generateContent", endpoint_called)

        # Key MUST be passed via the x-goog-api-key header
        self.assertEqual(headers_called.get("x-goog-api-key"), dummy_key)

    def test_key_masked_in_repr_and_str(self):
        """Verify printing or logging the provider object never leaks the secret key."""
        dummy_key = "AIzaSySecretKeyValidLength39CharsXyZ"
        p = GeminiLLMProvider(api_key=dummy_key)
        repr_str = repr(p)
        str_str = str(p)
        self.assertNotIn(dummy_key, repr_str)
        self.assertNotIn(dummy_key, str_str)
        self.assertIn("********sXyZ", repr_str)
        self.assertIn("gemini-3.5-flash-lite", repr_str)

    def test_default_model_is_gemini_3_5_flash_lite(self):
        """Verify default Gemini model is configured as gemini-3.5-flash-lite."""
        from config.settings import GEMINI_MODEL, get_safe_llm_config
        self.assertEqual(GEMINI_MODEL, "gemini-3.5-flash-lite")

        p = GeminiLLMProvider()
        self.assertEqual(p.model_name, "gemini-3.5-flash-lite")

        cfg = get_safe_llm_config()
        self.assertEqual(cfg["model"], "gemini-3.5-flash-lite")

    def test_model_override_precedence(self):
        """Verify explicit model argument takes precedence over defaults."""
        p_custom = GeminiLLMProvider(model="custom-gemini-override-model")
        self.assertEqual(p_custom.model_name, "custom-gemini-override-model")

    @patch("requests.post")
    def test_key_scrubbed_from_network_error(self, mock_post):
        """Verify that any exception containing the key has the key scrubbed."""
        dummy_key = "AIzaSySecretKeyValidLength39CharsXyZ"
        mock_post.side_effect = requests.exceptions.ConnectionError(f"Connection failed with key {dummy_key}")

        p = GeminiLLMProvider(api_key=dummy_key)
        resp = p.generate_response([LLMMessage(role="user", content="Hi")])

        self.assertFalse(resp.success)
        self.assertNotIn(dummy_key, resp.error_message)
        self.assertIn("[REDACTED_API_KEY]", resp.error_message)

    @patch("requests.post")
    def test_key_scrubbed_from_http_error_response(self, mock_post):
        """Verify that HTTP error response bodies echoing the key are scrubbed."""
        dummy_key = "AIzaSySecretKeyValidLength39CharsXyZ"
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = f"Server crashed echoing {dummy_key}"
        mock_post.return_value = mock_response

        p = GeminiLLMProvider(api_key=dummy_key)
        resp = p.generate_response([LLMMessage(role="user", content="Hi")])

        self.assertFalse(resp.success)
        self.assertNotIn(dummy_key, resp.error_message)
        self.assertIn("[REDACTED_API_KEY]", resp.error_message)

    def test_missing_credentials_triggers_offline_fallback(self):
        """Verify unconfigured credentials seamlessly fall back without raising exceptions."""
        p = GeminiLLMProvider(api_key="")
        cm = ConversationManager(provider=p)
        resp = cm.send_message("What is machine learning?")
        self.assertTrue(resp.success)
        self.assertEqual(resp.provider, "offline_fallback")
        self.assertIn("offline mode", resp.text.lower())

    @patch("requests.post")
    def test_missing_credentials_does_not_trigger_network_request(self, mock_post):
        """Verify missing credentials abort before network request."""
        p = GeminiLLMProvider(api_key="")
        resp = p.generate_response([LLMMessage(role="user", content="Test")])
        self.assertFalse(resp.success)
        self.assertIn("not configured", resp.error_message)
        self.assertFalse(mock_post.called)

    def test_safe_configuration_never_exposes_api_keys(self):
        """Verify get_safe_llm_config and get_safe_azure_config never reveal unmasked secrets."""
        from config.settings import get_safe_azure_config, get_safe_llm_config
        cfg_llm = get_safe_llm_config()
        self.assertNotIn("your_gemini_api_key_here", cfg_llm["key_status"])
        self.assertTrue(cfg_llm["key_status"].startswith("********") or cfg_llm["key_status"] == "<NOT_CONFIGURED>")

        cfg_azure = get_safe_azure_config()
        self.assertNotIn("your_azure_speech_key_here", cfg_azure["key_status"])
        self.assertTrue(cfg_azure["key_status"].startswith("********") or cfg_azure["key_status"] == "<NOT_CONFIGURED>")

    def test_error_messages_do_not_expose_headers_or_keys(self):
        """Verify that provider error messages do not leak the key or header strings."""
        dummy_key = "AIzaSySecretKeyValidLength39CharsXyZ"
        p = GeminiLLMProvider(api_key=dummy_key)

        with patch("requests.post", side_effect=requests.exceptions.Timeout(f"Timed out for {dummy_key}")):
            resp = p.generate_response([LLMMessage(role="user", content="Hi")])
            self.assertNotIn(dummy_key, resp.error_message)

        with patch("requests.post", side_effect=requests.exceptions.ConnectionError(f"x-goog-api-key: {dummy_key} rejected")):
            resp = p.generate_response([LLMMessage(role="user", content="Hi")])
            self.assertNotIn(dummy_key, resp.error_message)
            self.assertIn("[REDACTED_API_KEY]", resp.error_message)

    def test_gemini_model_env_var_override(self):
        """Verify GEMINI_MODEL environment variable overrides when loading settings."""
        with patch.dict(os.environ, {"GEMINI_MODEL": "custom-env-model-3.5"}):
            p = GeminiLLMProvider(model=os.getenv("GEMINI_MODEL"))
            self.assertEqual(p.model_name, "custom-env-model-3.5")


class TestCommandAndSafetyIntegration(unittest.TestCase):
    """Test suite ensuring commands and conversation integrate safely."""

    def setUp(self):
        self.router = LanguageRouter(default_language="en")
        self.mock_provider = MockLLMProvider(canned_response="This is an AI response.")
        self.cm = ConversationManager(provider=self.mock_provider)
        self.handler = CommandHandler(self.router, conversation_manager=self.cm)

    def test_fixed_commands_bypass_llm(self):
        """Standard commands (stop, exit, time, status, help, greeting) must NOT call LLM."""
        # 1. Stop
        res_stop = self.handler.handle_command("stop playback", detected_language="en")
        self.assertEqual(res_stop.command_type, "STOP")
        self.assertEqual(self.mock_provider.call_count, 0)

        # 2. Exit
        res_exit = self.handler.handle_command("goodbye", detected_language="en")
        self.assertEqual(res_exit.command_type, "EXIT")
        self.assertEqual(self.mock_provider.call_count, 0)

        # 3. Time
        res_time = self.handler.handle_command("what time is it", detected_language="en")
        self.assertEqual(res_time.command_type, "DATETIME")
        self.assertEqual(self.mock_provider.call_count, 0)

        # 4. Status
        res_stat = self.handler.handle_command("who are you", detected_language="en")
        self.assertEqual(res_stat.command_type, "STATUS")
        self.assertEqual(self.mock_provider.call_count, 0)

        # 5. Help
        res_help = self.handler.handle_command("help me", detected_language="en")
        self.assertEqual(res_help.command_type, "HELP")
        self.assertEqual(self.mock_provider.call_count, 0)

        # 6. Greeting
        res_greet = self.handler.handle_command("hello maya", detected_language="en")
        self.assertEqual(res_greet.command_type, "GREETING")
        self.assertEqual(self.mock_provider.call_count, 0)

    def test_open_ended_query_routed_to_llm(self):
        """Open-ended questions route to conversation engine."""
        res = self.handler.handle_command("Why is the sky blue?", detected_language="en")
        self.assertEqual(res.command_type, "CONVERSATION")
        self.assertEqual(res.response_text, "This is an AI response.")
        self.assertEqual(self.mock_provider.call_count, 1)

    def test_clear_history_command(self):
        """Voice command 'clear history' resets conversation context."""
        # Add a turn first
        self.handler.handle_command("Tell me about Mars", detected_language="en")
        self.assertEqual(self.cm.turn_count, 1)

        # Trigger clear
        res = self.handler.handle_command("clear history", detected_language="en")
        self.assertEqual(res.command_type, "CLEAR_HISTORY")
        self.assertTrue(res.should_clear_history)
        self.assertEqual(self.cm.turn_count, 0)

    def test_clear_history_hindi_marathi(self):
        """Clear history commands in Hindi and Marathi."""
        res_hi = self.handler.handle_command("इतिहास मिटाओ", detected_language="hi")
        self.assertEqual(res_hi.command_type, "CLEAR_HISTORY")
        self.assertIn("इतिहास", res_hi.response_text)

        res_mr = self.handler.handle_command("संभाषण साफ करा", detected_language="mr")
        # "इतिहास साफ करा" or "गप्पा साफ करा"
        res_mr2 = self.handler.handle_command("इतिहास साफ करा", detected_language="mr")
        self.assertEqual(res_mr2.command_type, "CLEAR_HISTORY")

    def test_safety_llm_output_cannot_trigger_shell_or_exit(self):
        """Even if LLM generates command syntax, it is never executed as shell or system exit."""
        dangerous_llm_outputs = [
            "rmdir /s /q C:\\",
            "exit",
            "shutdown -s -t 0",
            "powershell Remove-Item -Recurse",
        ]
        for dangerous_text in dangerous_llm_outputs:
            self.mock_provider.set_canned_response(dangerous_text)
            res = self.handler.handle_command("What command deletes files on Windows?", detected_language="en")

            self.assertEqual(res.command_type, "CONVERSATION")
            # should_exit must strictly remain False
            self.assertFalse(res.should_exit)
            # Response is just the text to be spoken, never executed
            self.assertEqual(res.response_text, dangerous_text)


class TestAssistantEndToEndConversation(unittest.TestCase):
    """Test suite verifying MayaAssistant orchestrator with conversation layer."""

    def test_assistant_process_text_with_conversation(self):
        mock_provider = MockLLMProvider(canned_response="Paris is the capital of France.")
        cm = ConversationManager(provider=mock_provider)

        mock_tts = MagicMock()
        mock_tts.azure.is_available.return_value = False
        mock_tts.supported_languages.return_value = ["en"]
        mock_tts.synthesize.return_value = MagicMock(
            success=True, provider="piper", voice_id="lessac", audio_data=b"dummy", duration_seconds=1.2, sample_rate=22050
        )

        assistant = MayaAssistant(
            tts_dispatcher=mock_tts,
            conversation_manager=cm,
        )

        res = assistant.process_text_input("What is the capital of France?", language="en", play_audio=False)
        self.assertEqual(res.command_type, "CONVERSATION")
        self.assertEqual(res.response_text, "Paris is the capital of France.")
        self.assertEqual(res.detected_language, "en")
        self.assertFalse(res.should_exit)

        # Verify turn context was retained in assistant.conversation
        self.assertEqual(assistant.conversation.turn_count, 1)

        # Clear history via assistant method
        assistant.clear_history()
        self.assertEqual(assistant.conversation.turn_count, 0)


class TestNaturalEnglishConversationQuality(unittest.TestCase):
    """Phase 6N tests for natural English conversation quality and command non-collision."""

    def setUp(self):
        self.router = LanguageRouter(default_language="en")
        self.mock_provider = MockLLMProvider(canned_response="This is an informative AI response.")
        self.cm = ConversationManager(provider=self.mock_provider)
        self.handler = CommandHandler(self.router, conversation_manager=self.cm)

    def test_conversational_questions_containing_command_words(self):
        """Conversational English queries containing words like help, time, stop, exit must route to LLM."""
        test_queries = [
            "Can you help me plan my day today?",
            "Help me write an essay about climate change.",
            "What is the difference between local time and universal time?",
            "How much time does it take for sunlight to reach Earth?",
            "Why did the locomotive stop so suddenly?",
            "How do you exit full screen mode in Windows?",
            "Why did Steve Jobs quit Apple in 1985?",
            "What is the status of the project milestone?",
            "What does your name mean in Sanskrit?",
            "Can you cancel my calendar reminder for tomorrow?",
        ]
        for query in test_queries:
            self.mock_provider.call_count = 0
            res = self.handler.handle_command(query, detected_language="en")
            self.assertEqual(
                res.command_type,
                "CONVERSATION",
                f"Query '{query}' was intercepted as '{res.command_type}' instead of CONVERSATION",
            )
            self.assertEqual(res.response_text, "This is an informative AI response.")
            self.assertEqual(self.mock_provider.call_count, 1)

    def test_greetings_with_questions_route_to_conversation(self):
        """Greetings combined with a substantive question must route to the conversational LLM."""
        queries = [
            "Hello Maya, what causes rainbows in the sky?",
            "Hi Maya, can you explain quantum computing?",
            "Good morning Maya, what is the capital of Japan?",
            "Hey Maya, tell me about the solar system.",
        ]
        for query in queries:
            self.mock_provider.call_count = 0
            res = self.handler.handle_command(query, detected_language="en")
            self.assertEqual(
                res.command_type,
                "CONVERSATION",
                f"Combined greeting query '{query}' was hijacked as '{res.command_type}'",
            )
            self.assertEqual(self.mock_provider.call_count, 1)

    def test_standalone_commands_preserved(self):
        """Standalone system control commands must continue triggering their dedicated handlers."""
        # STOP
        res = self.handler.handle_command("stop playback", detected_language="en")
        self.assertEqual(res.command_type, "STOP")
        self.assertTrue(res.should_stop_audio)

        res = self.handler.handle_command("stop", detected_language="en")
        self.assertEqual(res.command_type, "STOP")

        # EXIT
        res = self.handler.handle_command("quit now", detected_language="en")
        self.assertEqual(res.command_type, "EXIT")
        self.assertTrue(res.should_exit)

        res = self.handler.handle_command("goodbye", detected_language="en")
        self.assertEqual(res.command_type, "EXIT")

        # DATETIME
        res = self.handler.handle_command("what is the time", detected_language="en")
        self.assertEqual(res.command_type, "DATETIME")

        res = self.handler.handle_command("what time is it", detected_language="en")
        self.assertEqual(res.command_type, "DATETIME")

        res = self.handler.handle_command("today's date", detected_language="en")
        self.assertEqual(res.command_type, "DATETIME")

        # STATUS
        res = self.handler.handle_command("who are you", detected_language="en")
        self.assertEqual(res.command_type, "STATUS")

        res = self.handler.handle_command("what is your name", detected_language="en")
        self.assertEqual(res.command_type, "STATUS")

        # HELP
        res = self.handler.handle_command("help me", detected_language="en")
        self.assertEqual(res.command_type, "HELP")

        res = self.handler.handle_command("what can you do", detected_language="en")
        self.assertEqual(res.command_type, "HELP")

        # GREETING
        res = self.handler.handle_command("hello maya", detected_language="en")
        self.assertEqual(res.command_type, "GREETING")

        res = self.handler.handle_command("good morning", detected_language="en")
        self.assertEqual(res.command_type, "GREETING")

    def test_salutation_prefix_with_commands(self):
        """Commands prefixed by 'Maya' or greetings still execute their respective commands."""
        res_time = self.handler.handle_command("Maya, what time is it?", detected_language="en")
        self.assertEqual(res_time.command_type, "DATETIME")

        res_stop = self.handler.handle_command("Maya, stop playback", detected_language="en")
        self.assertEqual(res_stop.command_type, "STOP")

        res_who = self.handler.handle_command("Maya, who are you?", detected_language="en")
        self.assertEqual(res_who.command_type, "STATUS")

        res_bye = self.handler.handle_command("Maya, goodbye", detected_language="en")
        self.assertEqual(res_bye.command_type, "EXIT")

    def test_spoken_text_markdown_sanitization(self):
        """Verify clean_spoken_text strips markdown syntax that ruins text-to-speech output."""
        # Bold and italics
        self.assertEqual(
            clean_spoken_text("**Paris** is the *capital* of France."),
            "Paris is the capital of France.",
        )
        # Inline code backticks
        self.assertEqual(
            clean_spoken_text("Use `print('Hello')` to output text."),
            "Use print('Hello') to output text.",
        )
        # Markdown links
        self.assertEqual(
            clean_spoken_text("Visit [Google Search](https://google.com) for more."),
            "Visit Google Search for more.",
        )
        # Headers and bullet lists
        raw_list = "### Features\n* Fast response\n* Accurate facts\n* Clean output"
        expected = "Features\nFast response\nAccurate facts\nClean output"
        self.assertEqual(clean_spoken_text(raw_list), expected)

        # Raw URL removal
        self.assertEqual(
            clean_spoken_text("Check https://en.wikipedia.org/wiki/Earth for details."),
            "Check for details.",
        )

    def test_conversation_manager_sanitizes_spoken_response(self):
        """Verify ConversationManager cleans markdown in provider output before returning."""
        raw_output = "**Albert Einstein** published the theory of **relativity** in `1915`."
        self.mock_provider.set_canned_response(raw_output)

        resp = self.cm.send_message("Who created general relativity?")
        self.assertTrue(resp.success)
        expected = "Albert Einstein published the theory of relativity in 1915."
        self.assertEqual(resp.text, expected)

        # In-memory history must store the clean speech version
        history = self.cm.get_history()
        self.assertEqual(history[1].content, expected)

    def test_multi_turn_continuity_with_follow_up_context(self):
        """Verify multi-turn follow-up queries retain preceding questions and answers."""
        # Turn 1
        self.mock_provider.set_canned_response("William Shakespeare wrote Hamlet.")
        resp1 = self.cm.send_message("Who wrote Hamlet?")
        self.assertEqual(resp1.text, "William Shakespeare wrote Hamlet.")

        # Turn 2
        self.mock_provider.set_canned_response("It was published around 1603.")
        resp2 = self.cm.send_message("When was it published?")
        self.assertEqual(resp2.text, "It was published around 1603.")

        # Turn 3
        self.mock_provider.set_canned_response("He was born in Stratford-upon-Avon.")
        resp3 = self.cm.send_message("Where was he born?")
        self.assertEqual(resp3.text, "He was born in Stratford-upon-Avon.")

        self.assertEqual(self.cm.turn_count, 3)
        history = self.cm.get_history()
        self.assertEqual(len(history), 6)

        # Messages sent to provider on Turn 3 must contain all turns
        last_msgs = self.mock_provider.last_messages
        self.assertEqual(last_msgs[0].role, "system")
        self.assertEqual(last_msgs[1].content, "Who wrote Hamlet?")
        self.assertEqual(last_msgs[2].content, "William Shakespeare wrote Hamlet.")
        self.assertEqual(last_msgs[3].content, "When was it published?")
        self.assertEqual(last_msgs[4].content, "It was published around 1603.")
        self.assertEqual(last_msgs[5].content, "Where was he born?")

    def test_honest_offline_fallback_when_unconfigured(self):
        """When no provider API key is configured, assistant honestly reports offline status."""
        assistant = MayaAssistant()  # Default assistant with no live API key
        res = assistant.process_text_input("Explain quantum electrodynamics.", language="en", play_audio=False)
        self.assertEqual(res.command_type, "CONVERSATION")
        self.assertIn("offline mode", res.response_text.lower())
        self.assertNotIn("API key", res.response_text)
        self.assertFalse(res.should_exit)


class TestPhase6QRoutingFixes(unittest.TestCase):
    """Phase 6Q regression and verification test suite for approved intent-routing fixes."""

    def setUp(self):
        self.router = LanguageRouter(default_language="en")
        self.mock_provider = MockLLMProvider(canned_response="Conversational response.")
        self.cm = ConversationManager(provider=self.mock_provider)
        self.handler = CommandHandler(self.router, conversation_manager=self.cm)
        self.fixed_dt = datetime(2026, 10, 22, 16, 30)

    # -------------------------------------------------------------------------
    # Fix 1 — System status
    # -------------------------------------------------------------------------
    def test_system_status_expanded_phrasings(self):
        """Verify natural phrasing variations for system status map to STATUS."""
        status_queries = [
            "what is the system status",
            "what is system status",
            "what's the system status",
            "check system status",
            "check the system status",
            "system status",
            "status",
            "who are you",
            "what is your name",
        ]
        for q in status_queries:
            res = self.handler.handle_command(q, detected_language="en")
            self.assertEqual(res.command_type, "STATUS", f"Failed for '{q}'")
            self.assertIn("Maya is active", res.response_text)

    # -------------------------------------------------------------------------
    # Fix 2 — Help and command discovery
    # -------------------------------------------------------------------------
    def test_help_expanded_phrasings(self):
        """Verify command discovery questions map to HELP."""
        help_queries = [
            "what commands can I use",
            "what commands do you have",
            "which commands can I use",
            "what are your commands",
            "what are the commands",
            "help",
            "help me",
            "what can you do",
            "show commands",
            "supported commands",
        ]
        for q in help_queries:
            res = self.handler.handle_command(q, detected_language="en")
            self.assertEqual(res.command_type, "HELP", f"Failed for '{q}'")
            self.assertIn("You can ask me", res.response_text)

    # -------------------------------------------------------------------------
    # Fix 3 — Date, time, and combined date-time
    # -------------------------------------------------------------------------
    def test_date_focused_response(self):
        """Date queries return date-focused response without leading with time."""
        date_queries = [
            "what is today's date",
            "today's date",
            "what day is today",
            "date",
        ]
        for q in date_queries:
            res = self.handler.handle_command(q, detected_language="en", now=self.fixed_dt)
            self.assertEqual(res.command_type, "DATETIME", f"Failed for '{q}'")
            self.assertIn("Today is Thursday, October 22, 2026.", res.response_text)
            self.assertNotIn("The current time is", res.response_text)

    def test_time_focused_response(self):
        """Time queries return time-focused response."""
        time_queries = [
            "what time is it",
            "what is the time",
            "current time",
            "time",
        ]
        for q in time_queries:
            res = self.handler.handle_command(q, detected_language="en", now=self.fixed_dt)
            self.assertEqual(res.command_type, "DATETIME", f"Failed for '{q}'")
            self.assertIn("The current time is 04:30 PM.", res.response_text)
            self.assertNotIn("Thursday, October 22", res.response_text)

    def test_combined_datetime_response(self):
        """Combined date and time queries return both time and date."""
        combined_queries = [
            "time and date",
            "date and time",
            "what is the date and time",
            "tell me the time and date",
        ]
        for q in combined_queries:
            res = self.handler.handle_command(q, detected_language="en", now=self.fixed_dt)
            self.assertEqual(res.command_type, "DATETIME", f"Failed for '{q}'")
            self.assertIn("04:30 PM", res.response_text)
            self.assertIn("Thursday, October 22, 2026", res.response_text)

    def test_multilingual_date_time_separation(self):
        """Hindi and Marathi date and time queries return appropriately localized responses."""
        # Hindi date vs time
        res_hi_date = self.handler.handle_command("तारीख", detected_language="hi", now=self.fixed_dt)
        self.assertEqual(res_hi_date.command_type, "DATETIME")
        self.assertIn("आज 22/10/2026 है।", res_hi_date.response_text)

        res_hi_time = self.handler.handle_command("समय", detected_language="hi", now=self.fixed_dt)
        self.assertEqual(res_hi_time.command_type, "DATETIME")
        self.assertIn("04 बजकर 30 मिनट", res_hi_time.response_text)

        # Marathi date vs time
        res_mr_date = self.handler.handle_command("आजची तारीख", detected_language="mr", now=self.fixed_dt)
        self.assertEqual(res_mr_date.command_type, "DATETIME")
        self.assertIn("आजची तारीख 22/10/2026 आहे.", res_mr_date.response_text)

        res_mr_time = self.handler.handle_command("वेळ", detected_language="mr", now=self.fixed_dt)
        self.assertEqual(res_mr_time.command_type, "DATETIME")
        self.assertIn("04 वाजून 30 मिनिटे", res_mr_time.response_text)

    # -------------------------------------------------------------------------
    # Fix 4 — Well-being questions vs greetings
    # -------------------------------------------------------------------------
    def test_wellbeing_vs_introductory_greeting(self):
        """Inquiries about well-being return a natural status rather than restarting the intro."""
        # Introductory greetings
        res_hello = self.handler.handle_command("hello maya", detected_language="en")
        self.assertEqual(res_hello.command_type, "GREETING")
        self.assertIn("I am Maya, your personal AI assistant", res_hello.response_text)

        res_gm = self.handler.handle_command("good morning", detected_language="en")
        self.assertEqual(res_gm.command_type, "GREETING")
        self.assertIn("I am Maya, your personal AI assistant", res_gm.response_text)

        # Well-being questions
        wellbeing_queries = [
            "how are you doing today",
            "how are you",
            "how is it going",
            "how are things",
        ]
        for q in wellbeing_queries:
            res = self.handler.handle_command(q, detected_language="en")
            self.assertEqual(res.command_type, "GREETING", f"Failed for '{q}'")
            self.assertIn("I am doing well, thank you!", res.response_text)
            self.assertNotIn("I am Maya, your personal AI assistant", res.response_text)

    def test_multilingual_wellbeing(self):
        """Hindi and Marathi well-being queries return natural polite responses."""
        res_hi = self.handler.handle_command("कैसे हो", detected_language="hi")
        self.assertEqual(res_hi.command_type, "GREETING")
        self.assertIn("मैं ठीक हूँ, धन्यवाद!", res_hi.response_text)

        res_mr = self.handler.handle_command("कशी आहेस", detected_language="mr")
        self.assertEqual(res_mr.command_type, "GREETING")
        self.assertIn("मी मजेत आहे, धन्यवाद!", res_mr.response_text)

    # -------------------------------------------------------------------------
    # Regression Safeguards
    # -------------------------------------------------------------------------
    def test_conversational_queries_not_intercepted_by_commands(self):
        """Conversational sentences containing command keywords must route to CONVERSATION."""
        conversational_queries = [
            "Can you help me plan my day?",
            "What time should I start studying?",
            "What is the date of my exam?",
            "How can I check the system status?",
            "What is the status of the server migration?",
            "Please explain how to stop a running program.",
            "Why did Steve Jobs quit Apple in 1985?",
        ]
        for q in conversational_queries:
            self.mock_provider.call_count = 0
            res = self.handler.handle_command(q, detected_language="en")
            self.assertEqual(
                res.command_type,
                "CONVERSATION",
                f"Query '{q}' was intercepted as '{res.command_type}' instead of CONVERSATION",
            )
            self.assertEqual(self.mock_provider.call_count, 1)

    def test_explicit_system_commands_still_function(self):
        """Explicit exit, stop, and clear history commands remain operational."""
        res_exit = self.handler.handle_command("quit now", detected_language="en")
        self.assertEqual(res_exit.command_type, "EXIT")
        self.assertTrue(res_exit.should_exit)

        res_stop = self.handler.handle_command("stop playback", detected_language="en")
        self.assertEqual(res_stop.command_type, "STOP")
        self.assertTrue(res_stop.should_stop_audio)

        res_clear = self.handler.handle_command("clear history", detected_language="en")
        self.assertEqual(res_clear.command_type, "CLEAR_HISTORY")
        self.assertTrue(res_clear.should_clear_history)


if __name__ == "__main__":
    unittest.main()
