# MAYA API Reference (`/api/v1`)

All `/api/v1/*` routes (except `/health`, `/ready`, `/api/v1/auth/login`, and `/api/v1/auth/refresh`) require either `Authorization: Bearer <jwt>` or `X-Device-Token: <maya_dev_...>`.

## Health & Readiness
- `GET /health` — Service liveness probe.
- `GET /ready` — Database connectivity readiness probe.

## Authentication & Devices
- `POST /api/v1/auth/login` — Exchange owner credentials for access + refresh JWTs.
- `POST /api/v1/auth/refresh` — Rotate JWT pair using valid unrevoked refresh token.
- `POST /api/v1/auth/logout` — Revoke current access JWT `jti`.
- `GET /api/v1/auth/me` — Inspect authenticated principal & device metadata.
- `POST /api/v1/devices/enroll` — Enroll a new companion/browser device (returns one-time `device_token`).
- `GET /api/v1/devices` — List enrolled devices and revocation status.
- `POST /api/v1/devices/{device_id}/revoke` — Immediately revoke device access.

## Conversations & Chat
- `GET /api/v1/conversations` — List owner conversations.
- `POST /api/v1/conversations` — Create conversation thread.
- `GET /api/v1/conversations/{id}/messages` — Retrieve ordered message history.
- `POST /api/v1/conversations/{id}/summarize` — Summarize conversation and persist summary.
- `DELETE /api/v1/conversations/{id}` — Delete conversation and messages.
- `POST /api/v1/chat/turn` — Execute full MAYA turn (fast-path or LLM + memory + gated tools).
- `POST /api/v1/chat/stream` — Server-Sent Events (`text/event-stream`) streaming chat turn.

## Voice
- `GET /api/v1/voice/status` — Active STT/TTS provider readiness.
- `POST /api/v1/voice/turn` — Multipart audio upload (`audio`, `language`, optional `text_fallback`).
- `POST /api/v1/voice/text-turn` — Text/Web-Speech transcript turn returning synthesized audio or browser-speech directive.
- `WS /api/v1/voice/ws` — Bi-directional WebSocket supporting binary PCM16 frames, VAD feedback, `start_turn`, `barge_in`, and `text_turn`.

## Memory
- `GET /api/v1/memory` — List memories (`category`, `approved_only` filters).
- `GET /api/v1/memory/search?q=...` — Vector + lexical similarity retrieval.
- `POST /api/v1/memory` — Create explicit memory item with privacy & retention.
- `PATCH /api/v1/memory/{id}` — Correct content, category, privacy, or approval flag.
- `DELETE /api/v1/memory/{id}?hard=false` — Soft or hard delete memory.
- `POST /api/v1/memory/purge-expired` — Purge memories past retention deadline.

## Tasks, Approvals, Tools & Evolution
- `GET /api/v1/tasks` / `POST /api/v1/tasks` / `POST /api/v1/tasks/process-next` / `POST /api/v1/tasks/{id}/cancel`
- `GET /api/v1/approvals` / `POST /api/v1/approvals/{id}/decide`
- `GET /api/v1/tools` / `POST /api/v1/tools/execute`
- `GET /api/v1/evolution/proposals` / `POST /api/v1/evolution/proposals`
- `GET /api/v1/providers` / `GET /api/v1/audit`
