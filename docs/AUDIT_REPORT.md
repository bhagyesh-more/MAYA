# MAYA Codebase Audit Report (Checkpoint A)

**Baseline Commit:** `3e296d7f3c31f715042b27ebb2ab2c3bd78e2669` (`master`)  
**Migration Branch:** `feat/phase1-cloud-first-transformation`  
**Audit Date:** 2026-12-11  
**Baseline Runtime:** Python 3.11.9 (Windows 10/11, `venv/`)  

---

## 1. Repository Protection & Recovery Verification

| Check | Status | Details |
| :--- | :--- | :--- |
| Baseline commit verified | PASS | `3e296d7f3c31f715042b27ebb2ab2c3bd78e2669` (`chore: establish protected MAYA legacy baseline`) |
| Clean working tree at start | PASS | `git status` clean prior to migration |
| Migration branch created | PASS | `feat/phase1-cloud-first-transformation` branched from `master` |
| Remote backup | NONE | `git remote -v` empty; local repo only (no force-push/rewrite performed) |
| Rollback snapshots preserved | PASS | All 11 `_rollback_milestone*` directories intact and excluded via `.gitignore` |
| Secrets & caches excluded | PASS | `.env`, `venv/`, `.cache/`, `*.wav`, `_rollback_milestone*/` verified ignored by `git check-ignore` |

---

## 2. Baseline Test Evidence (Pre-Transformation)

Executed in `venv\Scripts\python.exe -m unittest` against all 10 unit/integration test modules (hardware mic/speaker scripts excluded):

- **Command:** `.\venv\Scripts\python.exe -m unittest tests/test_assistant.py tests/test_conversation.py tests/test_persistent_stream.py tests/test_ring_buffer.py tests/test_wake_detector.py tests/test_wake_worker.py tests/test_command_capture.py tests/test_barrier_manager.py tests/test_wake_worker_barrier_integration.py tests/test_orchestrator.py -v`
- **Result:** **238 tests ran in 12.051s — OK (0 failures, 0 errors, 0 skipped)**

Hardware/Benchmark scripts (require live microphone/speakers/samples, not run automatically):
- `tests/test_audio_devices.py` (PortAudio mic/speaker loopback)
- `tests/test_tts.py` (Live speaker playback of Piper/Azure)
- `tests/test_stt_bench.py`, `tests/eval_*.py` (Whisper CPU/WER evaluation scripts)

---

## 3. Complete File-by-File Audit & Classification

Classification Legend:
- **A** — Reuse directly
- **B** — Reuse after refactoring
- **C** — Rebuild with legacy code as reference
- **D** — Edge-device-only (preserve for `apps/device_companion`)
- **E** — Retire after replacement (keep legacy `src/` intact during Phase 1 for compatibility/reference)

### 3.1 Configuration & Entry Points

| Component / File | Classification | Dependencies | Portability & Notes | Target Destination |
| :--- | :---: | :--- | :--- | :--- |
| `main.py` | **D / E** | `sounddevice`, `src.core.assistant`, `config.settings` | Uses `sys.stdout.reconfigure(encoding="utf-8")` and `sounddevice` directly; keep as legacy CLI entry point while cloud entry point lives in `apps/api/main.py`. | Legacy preserved; cloud entry in `apps/api/main.py` |
| `config/settings.py` | **B** | `python-dotenv`, `os`, `pathlib` | Hardcodes Drive D: `.cache` dirs creation on import (`mkdir` side effect) and Windows assumptions in comments; replace with Pydantic Settings (`core/config.py`) for cloud while preserving `config/settings.py` for legacy tests. | `core/config.py` (new Pydantic Settings) + legacy `config/settings.py` preserved |
| `requirements.txt` | **B** | `sounddevice`, `faster-whisper`, `azure-cognitiveservices-speech`, `piper-tts`, `pyttsx3` | Contains Windows-specific `pyttsx3` / local audio deps. Split into cloud `requirements.txt` / `pyproject.toml` and `apps/device_companion/requirements-edge.txt`. | Split cloud vs edge requirements |

### 3.2 Core Modules (`src/core/`)

| Component / File | Classification | Key Symbols | Portability & Technical Findings | Target Destination |
| :--- | :---: | :--- | :--- | :--- |
| `src/core/assistant.py` | **C** | `MayaAssistant`, `AssistantState`, `InteractionResult` | Synchronous single-user desktop loop tightly coupled to `sounddevice` capture/player and `WhisperEngine`. State machine (`IDLE/LISTENING/TRANSCRIBING/RESPONDING/STOPPED`) and `InteractionResult` pattern serve as reference for cloud `MayaCoreOrchestrator`. | `core/reasoning/orchestrator.py` (rebuilt async cloud-first) |
| `src/core/commands.py` | **B** | `CommandHandler`, `CommandResult` | Valuable deterministic fast-path regex/keyword matcher for `en`, `hi`, `mr` (`GREETING`, `DATETIME`, `STATUS`, `HELP`, `STOP`, `EXIT`, `CLEAR_HISTORY`). Pure Python (`re`, `datetime`), zero Windows dependencies! Reused as MAYA's deterministic fast-path router. | `core/reasoning/fast_path.py` (adapted/reused) |
| `src/core/conversation.py` | **B** | `ConversationManager`, `DEFAULT_SYSTEM_PROMPT`, `clean_spoken_text` | `clean_spoken_text()` is pure regex/stdlib and directly reusable for TTS text sanitization. `ConversationManager` is in-memory only (`self._history`); rebuild/extend with PostgreSQL persistence, memory context injection, and summarization, keeping `clean_spoken_text`. | `core/conversation/service.py` + `capabilities/voice/sanitizer.py` |
| `src/core/llm_base.py` | **B** | `BaseLLMProvider`, `LLMMessage`, `LLMResponse` | Clean ABC + dataclasses; lacks async, streaming, tool/function calling, health tracking, and retry metadata. Extend into `providers/llm/base.py`. | `providers/llm/base.py` |
| `src/core/llm_provider.py` | **B** | `GeminiLLMProvider`, `OfflineFallbackProvider`, `MockLLMProvider` | `GeminiLLMProvider` uses sync `requests.post` with `x-goog-api-key` header (good security hygiene: key masked in `__repr__` and scrubbed from errors). Note default model `gemini-3.5-flash-lite` in legacy `.env.example` should be updated to verified/configurable Gemini model IDs (e.g. `gemini-2.5-flash` / `gemini-2.5-flash-lite`). `OfflineFallbackProvider` has clean EN/HI/MR Devanagari heuristics. | `providers/llm/gemini.py`, `providers/llm/fallback.py`, `providers/llm/mock.py` |

### 3.3 Language & Speech (`src/language/`, `src/stt/`, `src/tts/`)

| Component / File | Classification | Key Symbols | Portability & Technical Findings | Target Destination |
| :--- | :---: | :--- | :--- | :--- |
| `src/language/router.py` | **A / B** | `LanguageRouter` | Pure Python (`datetime`, `logging`), zero platform coupling. Supports `en`, `hi`, `mr` normalization and localized templates. Directly reusable in core/voice! Note: `get_localized_status` mentions "Azure Ava / Piper/Local" — add cloud status template. | `core/context/language.py` (reused/adapted) |
| `src/stt/whisper_engine.py` | **B / D** | `WhisperEngine`, `TranscriptionResult` | Wraps `faster-whisper` on CPU (`int8`). Cloud servers without 500MB+ local model or on low-RAM free tiers (512MB Render) cannot load `small` Whisper in-process, so `WhisperEngine` becomes an optional edge/heavy-worker provider behind `providers/stt/base.py`, alongside cloud API STT adapters (Groq/Deepgram/OpenAI-compatible/browser Web Speech). | `providers/stt/whisper_local.py` + `apps/device_companion/` |
| `src/tts/base.py` | **B** | `BaseTTS`, `TTSResult` | Clean interface; extend for async synthesis and chunk streaming (`synthesize_stream`). | `providers/tts/base.py` |
| `src/tts/dispatcher.py` | **B** | `HybridTTSDispatcher` | Routing logic (Azure -> Piper -> Windows SAPI) is solid; refactor into cloud-aware `TTSRouter` (Edge-TTS / Azure / Piper / Browser Web Speech fallback, no `WindowsTTSEngine` in Linux cloud). | `providers/tts/router.py` |
| `src/tts/azure_engine.py` | **B** | `AzureTTSEngine` | Uses `azure-cognitiveservices-speech` SDK; optional cloud provider when credentials are configured. | `providers/tts/azure.py` |
| `src/tts/offline_engine.py` | **D** | `PiperTTSEngine`, `WindowsTTSEngine` | `WindowsTTSEngine` uses `pyttsx3` (Windows SAPI5/COM — **not Linux cloud portable**). `PiperTTSEngine` uses `piper-tts` ONNX (portable if model files exist, suitable for edge/Docker with models). | `apps/device_companion/` (`WindowsTTSEngine` edge-only; `PiperTTSEngine` optional) |

### 3.4 Audio Pipeline & Concurrency (`src/audio/`)

| Component / File | Classification | Key Symbols | Portability & Technical Findings | Target Destination |
| :--- | :---: | :--- | :--- | :--- |
| `src/audio/persistent_stream.py` | **D (with A)** | `PersistentAudioStream`, `StreamChunk`, `StreamConfig` | Pure Python + NumPy + `queue.Queue` (only uses `sounddevice` if `stream_factory` is passed at `start()`). Excellent bounded generation-tracked stream engineering. | `apps/device_companion/audio/persistent_stream.py` |
| `src/audio/ring_buffer.py` | **A / D** | `AudioRingBuffer`, `RingBufferMetrics` | Pure NumPy circular buffer, zero hardware dependencies, 100% portable. Directly reusable for edge companion pre-roll & server audio buffering. | `apps/device_companion/audio/ring_buffer.py` |
| `src/audio/wake_detector.py` | **D** | `WakeDetector`, `WakeDetectorConfig` | Wraps `sherpa_onnx` with Windows System32 DLL isolation (`os.add_dll_directory`). Strictly **edge-device-only** (wake-word detection never runs on cloud). | `apps/device_companion/audio/wake_detector.py` |
| `src/audio/wake_worker.py` | **D** | `AudioWakeWorker`, `WakeWorkerEvent` | Thread-safe background wake/squelch/pre-roll coordinator. Strictly **edge-device-only**. | `apps/device_companion/audio/wake_worker.py` |
| `src/audio/command_capture.py` | **D** | `CommandCaptureAccumulator`, `CapturedUtterance` | Post-wake speech onset & trailing silence endpointing. Strictly **edge-device-only** (and reference for cloud VAD endpointing). | `apps/device_companion/audio/command_capture.py` |
| `src/audio/barrier_manager.py` | **A / D** | `BarrierManager`, `BarrierMessage`, `BarrierState` | Pure Python correlated mute/rearm handshake coordinator. Zero hardware coupling. Reusable for edge companion and barge-in sync. | `apps/device_companion/audio/barrier_manager.py` |
| `src/audio/orchestrator.py` | **A / D** | `OrchestratorStateMachine`, `SessionToken`, `evaluate_listening_readiness` | Exemplary lock-check-update-unlock-execute state machine with `SessionToken` stale-event rejection. Preserve for edge companion; reuse `SessionToken` & lock discipline patterns in cloud voice/core orchestrator. | `apps/device_companion/audio/orchestrator.py` |
| `src/audio/capture.py` | **D** | `AudioCapture` | Imports `sounddevice` at module top-level (fails on headless Linux without PortAudio!). Edge-device-only. | `apps/device_companion/audio/capture.py` |
| `src/audio/player.py` | **D** | `AudioPlayer` | Imports `sounddevice` at module top-level. Edge-device-only. | `apps/device_companion/audio/player.py` |

---

## 4. Key Portability & Security Findings

1. **Windows / Desktop Coupling in Legacy `src/`:**
   - `src/audio/capture.py`, `src/audio/player.py`, `main.py` import `sounddevice` at module import time (requires PortAudio shared library on Linux containers).
   - `src/tts/offline_engine.py` uses `pyttsx3` / Windows SAPI5 voices.
   - `src/audio/wake_detector.py` uses `win32` DLL loading (`onnxruntime.dll`) and Drive D: `.cache/models` paths.
   - `config/settings.py` creates `.cache` directories on import.
   - **Resolution:** Cloud runtime (`apps/api`, `core/`, `capabilities/`, `providers/`, `security/`) has **zero** imports of `sounddevice`, `pyttsx3`, `pywin32`, or `sherpa_onnx`. Edge-specific modules remain preserved in `src/` and wired cleanly into `apps/device_companion/`.

2. **Missing Cloud Capabilities in Legacy Baseline:**
   - No authentication, session management, device enrollment, or permission engine.
   - No database persistence (conversations lost on restart; no long-term memory).
   - No async HTTP/WebSocket API or React/PWA frontend.
   - No durable background job queue, tool registry, or controlled self-evolution pipeline.
   - Single LLM provider (`GeminiLLMProvider`) with sync `requests` and hardcoded legacy model name `gemini-3.5-flash-lite`.
