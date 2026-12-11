# MAYA Security & Permission Model

## 1. Core Security Invariants

1. **Authorization Lives Outside the LLM:** The model never grants itself permissions or overrides risk tiers.
2. **Memory Never Grants Authorization:** Stored memories are injected strictly as untrusted informational context.
3. **Secret Isolation:** API keys, JWT secrets, and database URLs are redacted from logs/errors (`redact_secrets`) and stripped from sandboxed environments (`build_sandbox_env`).
4. **Immutable Security Boundaries:** Autonomous self-evolution (`EvolutionService`) and tools are hard-blocked (`RiskLevel.LEVEL_4_FORBIDDEN`) from modifying `security/`, `core/config.py`, `apps/api/deps.py`, or `infrastructure/backups/`.

---

## 2. Five-Tier Risk Classification (`security/permissions/engine.py`)

| Risk Level | Category | Execution Policy |
| :---: | :--- | :--- |
| **Level 0** | Read-only | Auto-allowed for authenticated owner/device; audited. |
| **Level 1** | Reversible local actions | Auto-allowed for authenticated owner (e.g. staging unapproved memory candidates); audited. |
| **Level 2** | External actions | **Blocked until explicit owner approval** via `/api/v1/approvals/{id}/decide`. |
| **Level 3** | Sensitive operations | **Blocked until owner approval + strong confirmation** (`CONFIRM`). |
| **Level 4** | Forbidden operations | **Permanently denied** (bypassing safeguards, modifying security policy, raw unrestricted shell, secret export). |

---

## 3. Authentication & Device Lifecycle

- **Single-Owner Auth:** PBKDF2-HMAC-SHA256 (200,000 iterations) with constant-time `hmac.compare_digest`.
- **Sessions:** Signed HS256 JWT access & refresh tokens with unique `jti` claims; `/auth/logout` persists `jti` into `revoked_tokens`.
- **Device Companion Enrollment:** Owner generates a one-time `maya_dev_*` token stored only as a SHA-256 hash (`enrolled_devices.token_hash`). Devices can be immediately revoked via `POST /api/v1/devices/{id}/revoke`.
