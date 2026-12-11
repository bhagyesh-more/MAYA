# MAYA Provider Configuration Guide

## 1. LLM Providers (`providers/llm/`)
Configured via environment variables in `.env`:
- **Google Gemini (`GeminiLLMProvider`):** Set `GEMINI_API_KEY` and `GEMINI_MODEL` (default: `gemini-2.5-flash`). Credentials are sent exclusively via `x-goog-api-key` header and masked in all logs.
- **Groq (`OpenAICompatibleProvider`):** Set `GROQ_API_KEY` and `GROQ_MODEL` (default: `llama-3.3-70b-versatile`).
- **OpenAI / Compatible (`OpenAICompatibleProvider`):** Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`.
- **Ollama (`OpenAICompatibleProvider`):** Set `OLLAMA_BASE_URL` (e.g. `http://localhost:11434`) and `OLLAMA_MODEL`.
- **Automatic Fallback (`OfflineFallbackProvider`):** Activated automatically when no external provider is configured or all providers fail after retry.

## 2. STT & TTS Providers (`providers/stt/`, `providers/tts/`)
- **STT Priority:** Groq Whisper API -> OpenAI Whisper API -> Optional Local `faster-whisper` -> Browser Web Speech API / Text Fallback.
- **TTS Priority:** Azure Speech (`AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`) -> Piper ONNX (`PIPER_CACHE_DIR`) -> Browser Web Speech API (`BrowserSpeechFallbackProvider`).
