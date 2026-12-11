# MAYA — Cloud-First Personal AI Assistant (Phase 1)

MAYA is a modular, provider-independent, security-first personal AI assistant featuring persistent conversations, governed long-term memory, natural text and voice interaction across **English**, **Hindi**, and **Marathi**, durable background tasks, owner-gated permissions, a React + TypeScript PWA, and a secure laptop device companion.

---

## Key Capabilities

- **Cloud-First Modular Monolith (`apps/api`, `core/`, `capabilities/`, `providers/`, `security/`):** FastAPI + Pydantic v2 + SQLAlchemy 2.0 + Alembic + WebSockets + SSE streaming.
- **Provider-Independent AI (`providers/llm/`):** Async Gemini, OpenAI-compatible (OpenAI, Groq, Ollama), streaming, tool calling, retries, health tracking, and multilingual offline fallback.
- **Persistent Memory (`capabilities/memory/`):** Provenance, confidence, privacy levels (`private`/`standard`/`sensitive`), explicit user approval, correction, deletion, retention expiry, and vector similarity retrieval.
- **Voice System (`capabilities/voice/`, `providers/stt/`, `providers/tts/`):** Browser mic & WebSocket streaming, VAD, barge-in cancellation, text fallback, and preserved edge audio engineering for `apps/device_companion/`.
- **Security Outside the LLM (`security/`):** Single-owner PBKDF2 + JWT auth, revocable device companion tokens, 5-tier Risk Levels 0–4 `PermissionEngine`, secret redaction, audit logging, and protected security paths.
- **React + TypeScript PWA (`apps/web/`):** Conversations, voice controls, memory manager, background tasks, approval queue, device management, and provider/audit settings.
- **Legacy Preservation (`src/`, `main.py`, `tests/`):** Original baseline (`3e296d7f3c31f715042b27ebb2ab2c3bd78e2669` on `master`) and all 11 `_rollback_milestone*` directories preserved intact.

---

## Documentation Index

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Codebase Audit Report](docs/AUDIT_REPORT.md)
- [API Reference](docs/API.md)
- [Database Schema](docs/DATABASE_SCHEMA.md)
- [Security & Permission Model](docs/SECURITY_MODEL.md)
- [Provider Configuration Guide](docs/PROVIDER_GUIDE.md)
- [Voice Architecture](docs/VOICE_ARCHITECTURE.md)
- [Deployment & Free-Tier Hosting](docs/DEPLOYMENT.md)
- [Upstream Open-Source Register](docs/UPSTREAM_REGISTER.md)
- [Migration & Recovery Record](docs/MIGRATION_RECORD.md)
- [Known Limitations](docs/KNOWN_LIMITATIONS.md)
