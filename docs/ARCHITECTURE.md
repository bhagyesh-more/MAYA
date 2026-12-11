# MAYA Phase 1 Architecture Overview

MAYA is structured as a **cloud-first modular monolith** separating API/UI delivery, central intelligence, pluggable providers, capability engines, security enforcement, and edge device companions.

---

## 1. Repository Layout

```text
MAYA/
├── apps/
│   ├── api/                  # FastAPI + WebSockets + SSE + Rate Limiting + Auth
│   ├── web/                  # React + TypeScript PWA (Vite + Service Worker)
│   └── device_companion/     # Secure Windows/Edge companion & offline fast-path bridge
├── core/
│   ├── config.py             # Pydantic BaseSettings (portable Linux/Windows)
│   ├── identity/             # MAYA persona & safety prompt ownership
│   ├── conversation/         # Persistent SQLAlchemy conversation & summarization
│   ├── reasoning/            # Deterministic fast-path router + MayaOrchestrator
│   ├── context/              # LanguageRouter (en/hi/mr) & ContextAssembler
│   ├── planning/             # Multi-step task decomposition
│   └── state/                # ExecutionTrace & turn phase observability
├── capabilities/
│   ├── memory/               # Long-term memory (provenance, confidence, privacy, retention, vectors)
│   ├── voice/                # Streaming voice pipeline (VAD, turn tokens, barge-in, text fallback)
│   ├── tools/                # Schema-validated Tool & Skill registry
│   ├── automation/           # SQL/PostgreSQL-backed durable background job queue & approvals
│   ├── knowledge/            # Personal knowledge notes store
│   └── evolution/            # Controlled 10-step self-evolution pipeline
├── providers/
│   ├── llm/                  # Gemini, OpenAI/Groq/Ollama compat, OfflineFallback, LLMRouter
│   ├── stt/                  # Cloud Whisper REST, lazy LocalWhisper, MockSTT, STTRouter
│   ├── tts/                  # Azure, Piper ONNX, Browser Web Speech fallback, TTSRouter
│   └── search/               # Provider-independent search interface
├── security/
│   ├── authentication/       # PBKDF2-HMAC-SHA256 passwords, PyJWT tokens, device token hashing
│   ├── authorization/        # Principal identity & immutable protected-path guardrails
│   ├── permissions/          # Risk Levels 0..4 engine outside LLM control
│   ├── secrets/              # Secret masking, error redaction & sandbox env scrubbing
│   └── audit/                # Structured JSON & DB audit event service
├── infrastructure/
│   ├── docker/               # Multi-stage Dockerfile & Docker Compose (pgvector Postgres)
│   ├── cloud/                # Free-tier Render blueprint (no-card compatible)
│   ├── database/             # SQLAlchemy 2.0 ORM models & Alembic migrations
│   ├── backups/              # SQLite hot-backup & pg_dump recovery helpers
│   └── monitoring/           # Health & provider status snapshots
├── src/                      # Preserved legacy desktop implementation (100% intact)
├── vendor/                   # Pinned shallow clones of 8 upstream reference projects
└── tests/                    # Legacy unittest suite (238 tests) + Cloud pytest suite
```

---

## 2. Core Data & Control Flow

1. **Ingress:** Browser PWA or Device Companion authenticates via JWT (`Authorization: Bearer`) or enrolled device token (`X-Device-Token`).
2. **Fast Path vs Reasoning:** `MayaOrchestrator` checks `FastPathRouter` (wrapping legacy `CommandHandler`) for deterministic commands (`GREETING`, `DATETIME`, `STATUS`, `HELP`, `STOP`, `CLEAR_HISTORY`). Non-matching queries enter LLM reasoning.
3. **Context Assembly:** `ContextAssembler` injects MAYA's identity prompt, conversation summary, recent history, and user-approved memories (marked explicitly as informational context only, never authorization).
4. **LLM & Tool Execution:** `LLMRouter` dispatches across configured providers with retries and automatic fallback. Any LLM-requested tool call is evaluated independently by `PermissionEngine` (Risk Levels 0–4). Level 2/3 actions halt and create a persistent `ApprovalRequest`; Level 4 actions are permanently blocked.
5. **Voice Pipeline:** Browser mic or device companion streams audio over REST or `/api/v1/voice/ws` with PCM energy VAD, `turn_generation` barge-in cancellation, and seamless text / Web Speech fallback.
