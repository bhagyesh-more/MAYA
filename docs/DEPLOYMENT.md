# MAYA Deployment & Zero-Cost Hosting Assessment

## 1. Hosting Constraints

- **Budget:** Strictly ₹0 out-of-pocket, no payment card or card verification, no automatic billing.
- **Excluded:** AWS is completely excluded.

## 2. Verified Free-Tier Evaluation (As of 2026)

| Provider | Free Tier | Card Verification Required? | Always-Running? | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Oracle Cloud Always Free** | Up to 4 ARM OCPUs, 24 GB RAM | **Yes** (credit/debit card auth hold required at signup) | Yes (if not reclaimed) | **Blocked by no-card constraint** unless user supplies card verification |
| **Google Cloud Free Tier** | `e2-micro` + Cloud Run free allowance | **Yes** (billing card required for Cloud Compute/Run) | Yes (`e2-micro` in select US regions) | **Blocked by no-card constraint** (AI Studio API key itself needs no card) |
| **Azure for Students** | \$100 credit / 12 months + free services | **No** (requires verified academic email / student enrollment) | While credit lasts (pauses at \$0, no auto-charge) | **Eligible if owner has student verification** (time-limited 12-month renewable) |
| **Render (Free Web Service)** | 750 hours/month Docker/Python | **No** | **No** — sleeps after 15 min inactivity (~50s cold start) | **Best no-card compute host** (with sleep/cold-start limitation) |
| **Neon (Free PostgreSQL)** | 1 GB storage, pgvector supported | **No** | Compute scales to zero after 5 min idle (~500ms wake) | **Best no-card persistent PostgreSQL + pgvector host** |
| **Supabase (Free PostgreSQL)** | 500 MB storage | **No** | Pauses after 7 days of zero traffic | Alternative Postgres host |
| **Cloudflare Workers** | 100k req/day | **No** | Serverless only (cannot run long-lived FastAPI/Uvicorn + background worker natively) | Suitable only as optional edge proxy/PWA static CDN |

**Honest Assessment:** There is **no** permanently always-running, zero-sleep, persistent-worker cloud VM host available completely free **without** payment card verification or academic verification. The best ₹0 no-card architecture is **Render Free Docker Web Service + Neon Free PostgreSQL (pgvector)**, accepting ~50s wake latency after 15 minutes of idle time (or **Azure for Students** if eligible, or self-hosted Linux Docker host).

---

## 3. Local Development Setup

```powershell
# 1. Activate virtualenv & install cloud dependencies
.\venv\Scripts\Activate.ps1
pip install -r requirements-cloud.txt

# 2. Configure environment
Copy-Item .env.example .env
# Edit MAYA_OWNER_PASSWORD, MAYA_JWT_SECRET, and GEMINI_API_KEY

# 3. Run database migrations
alembic upgrade head

# 4. Build PWA frontend
Set-Location apps\web
npm install
npm run build
Set-Location ..\..

# 5. Start MAYA Cloud API + compiled PWA
uvicorn apps.api.main:app --host 0.0.0.0 --port 8000
```

## 4. Docker Compose (Linux Host / Self-Hosted)

```bash
docker compose -f infrastructure/docker/docker-compose.yml up --build -d
```

## 5. Backup & Recovery

- **SQLite:** Run `backup_sqlite(Path("data/maya.db"), Path("backups"))` from `infrastructure/backups/backup_db.py` (uses online `sqlite3.backup()`).
- **PostgreSQL:** Use `pg_dump --format=custom` via `build_pg_dump_command(...)` or Neon point-in-time branch restore.
