# MAYA Upstream Reference Repositories (`vendor/`)

This directory holds shallow, pinned checkouts of open-source projects studied during MAYA Phase 1 engineering.

## Rules
1. **Do NOT execute untrusted upstream code** from `vendor/` directly or auto-install their dependency trees into MAYA's runtime.
2. **Respect Licenses:** `ovos-core` (GPL-3.0) and `open-interpreter` v0.4.2 (AGPL-3.0) are copyleft; study their architecture only and never copy code from them into MAYA.
3. **Subdirectories are git-ignored** (`vendor/*/`) so nested `.git` metadata does not pollute MAYA's repository history. Exact URLs, tags, and commit SHAs are tracked in [`MANIFEST.json`](./MANIFEST.json) and [`../docs/UPSTREAM_REGISTER.md`](../docs/UPSTREAM_REGISTER.md).
