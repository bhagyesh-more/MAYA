# MAYA Database Schema (`infrastructure/database/models.py`)

Managed via SQLAlchemy 2.0 ORM and Alembic (`infrastructure/database/migrations/versions/0001_initial_schema.py`).

| Table | Purpose | Key Columns |
| :--- | :--- | :--- |
| `owner_accounts` | Single-owner credentials | `id`, `username`, `password_hash`, `preferred_language` |
| `enrolled_devices` | Browser/companion device keys | `id`, `owner_id`, `name`, `device_type`, `token_hash`, `is_revoked` |
| `revoked_tokens` | Revoked JWT JTIs | `jti`, `revoked_at`, `expires_at` |
| `conversations` | Persistent chat threads | `id`, `owner_id`, `title`, `language`, `summary`, `is_archived` |
| `messages` | Ordered turn history | `id`, `conversation_id`, `role`, `content`, `provider`, `model`, `trace_id` |
| `memory_items` | Governed long-term memory | `id`, `owner_id`, `category`, `content`, `provenance`, `confidence`, `privacy_level`, `user_approved`, `is_deleted`, `embedding_json`, `retention_expires_at` |
| `background_jobs` | Durable SQL job queue | `id`, `owner_id`, `job_type`, `status`, `risk_level`, `idempotency_key`, `attempts`, `run_at`, `result_json` |
| `approval_requests` | Owner approval gate queue | `id`, `owner_id`, `job_id`, `action_name`, `risk_level`, `status`, `strong_confirmation_required` |
| `audit_records` | Security & action audit log | `id`, `event_type`, `actor`, `action`, `outcome`, `risk_level`, `resource`, `device_id`, `details_json` |
| `evolution_proposals` | Controlled self-evolution log | `id`, `title`, `branch_name`, `status`, `spec_markdown`, `risk_report_json`, `test_report_json` |
