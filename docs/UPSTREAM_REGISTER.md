# MAYA Upstream Open-Source Register (Checkpoint B)

All upstream repositories were verified for canonical URL, maintenance status, license, runtime compatibility, and security advisories **before** shallow-cloning into `vendor/`. Untrusted upstream code is **never** executed and upstream dependency trees are **never** auto-installed.

---

## 1. Approved Upstream Register

| Project | Canonical Repository URL | Pinned Ref / Tag | Exact Commit SHA | License | Runtime / Python | Security Advisory Review | Role in MAYA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pipecat** | `https://github.com/pipecat-ai/pipecat.git` | `v1.9.0` | `04986090da1d15077a524f68c17b5b1cee99f774` | BSD-2-Clause | Python `>=3.11` | Reviewed CVE-2025-62373 (fixed `0.0.94`), CVE-2026-44716 (fixed `1.2.0`), CVE-2026-54695 (fixed `1.4.0`). `v1.9.0` includes all patches; dev runner not exposed. | Voice pipeline architecture reference & optional streaming adapter (`capabilities/voice/`). |
| **Mem0** | `https://github.com/mem0ai/mem0.git` | `v2.2.1` | `94c3fe9f238f3dbf29c9ce98643bd71eb13077cd` | Apache-2.0 | Python `>=3.10,<4.0` | Reviewed CVE-2026-116575 (fixed `2.0.18`), CVE-2026-31241, CVE-2026-59706. MAYA never exposes Mem0 endpoints directly; wrapped behind MAYA auth & policy. | Memory extraction/evaluation adapter interface (`capabilities/memory/mem0_adapter.py`). |
| **Letta** | `https://github.com/letta-ai/letta.git` | `0.16.8` | `1131535716e8a31c9a437f8695e25ac98f203a24` | Apache-2.0 | Python `>=3.11,<3.14` | Reviewed CVE-2026-77936/77937/77938 (unauth defaults, header spoofing, env leak in LocalSandbox). Avoided via MAYA-owned auth & secret isolation. | Tiered memory (core/recall/archival) & reflection design patterns. |
| **Leon** | `https://github.com/leon-ai/leon.git` | `develop` | `6fb21091c99f94c5910be756d34ab8214c4cc611` | MIT | Node.js `>=24` + Python | No critical advisories affecting reference patterns. | Skill/action manifest schema and registry patterns (`capabilities/tools/`). |
| **OpenVoiceOS (`ovos-core`)** | `https://github.com/OpenVoiceOS/ovos-core.git` | `v0.8.5` | `900033b99e7ec7ac47fe39d635aaa6b8446e80d0` | **GPL-3.0** | Python `>=3.8` | N/A (reference only). | **Architecture study only** (satellite/service bus decoupling). **No source copied due to GPL-3.0.** |
| **OpenJarvis** | `https://github.com/open-jarvis/OpenJarvis.git` | `v1.0.4` | `0eb7811df96cf139e6bd6d7fcc9b5cc4ff1418ff` | Apache-2.0 | Python `>=3.10,<3.14` | Active project; MAYA retains independent orchestration & auth. | Orchestration pipeline & multi-backend routing patterns. |
| **Ari VoiceCommand** | `https://github.com/DO0OG/Ari-VoiceCommand.git` | `v1.5.0` | `b3645e54c1c86ef7519c3792a7f502ee0890b8f7` | MIT | Python `3.11` | Reviewed desktop automation surface; MAYA restricts companion tools via permission engine. | Windows edge companion interaction & fast local action patterns. |
| **Open Interpreter** | `https://github.com/OpenInterpreter/open-interpreter.git` | `v0.4.2` | `13061d2ce0ac35344f04c5285e795415cccf259d` | **AGPL-3.0** (v0.4.2) | Python `>=3.10` | Inherent code-exec risk requires strict sandboxing & approval gates. | **Architecture study only** (isolated execution & confirmation flows). **No source copied due to AGPL-3.0.** |

---

## 2. License Compliance & Ownership Boundaries

1. **Copyleft Isolation:** `ovos-core` (`v0.8.5`, GPL-3.0) and `open-interpreter` (`v0.4.2`, AGPL-3.0) are strictly architectural references. Zero code is copied from either repository into MAYA.
2. **MAYA Sovereignty:** MAYA owns 100% of:
   - User identity & single-owner authentication (`security/authentication/`)
   - Risk-level authorization & approval policy (`security/permissions/`)
   - Memory policy, provenance, privacy classification, and retention (`capabilities/memory/`)
   - Secret isolation & audit logging (`security/secrets/`, `security/audit/`)
   - Core reasoning & orchestration (`core/`)
