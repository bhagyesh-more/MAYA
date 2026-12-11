# MAYA Voice Architecture

1. **Cloud-First Interaction (`capabilities/voice/pipeline.py`):**
   - Browser PWA records audio *only* when the user explicitly clicks **Speak** (zero passive background microphone activation).
   - Supports REST upload (`/api/v1/voice/turn`), Web-Speech transcript turn (`/api/v1/voice/text-turn`), and bi-directional WebSocket (`/api/v1/voice/ws`).
   - Incoming PCM16 frames pass through `compute_pcm16_rms()` energy VAD; `VoiceSession.interrupt_barge_in()` increments `turn_generation` to discard in-flight stale turns immediately.
   - Spoken responses are sanitized via legacy-preserved `clean_spoken_text()` (`src/core/conversation.py`) to strip markdown syntax before TTS.
2. **Edge Device Companion (`apps/device_companion/audio_bridge.py`):**
   - Preserves MAYA's legacy `src/audio/*` engineering (`PersistentAudioStream`, `AudioRingBuffer`, `WakeDetector`, `AudioWakeWorker`, `CommandCaptureAccumulator`, `BarrierManager`, `OrchestratorStateMachine`) strictly for local edge devices, keeping PortAudio/Windows DLLs isolated from the Linux cloud runtime.
