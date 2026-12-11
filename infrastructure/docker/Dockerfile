# Multi-stage Dockerfile for MAYA Cloud-First Assistant (API + Compiled PWA)
FROM node:22-alpine AS web-builder
WORKDIR /web
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MAYA_ENV=production

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY alembic.ini ./
COPY core/ ./core/
COPY capabilities/ ./capabilities/
COPY providers/ ./providers/
COPY security/ ./security/
COPY infrastructure/ ./infrastructure/
COPY apps/api/ ./apps/api/
COPY src/core/commands.py ./src/core/commands.py
COPY src/core/conversation.py ./src/core/conversation.py
COPY src/core/llm_base.py ./src/core/llm_base.py
COPY src/core/llm_provider.py ./src/core/llm_provider.py
COPY src/language/ ./src/language/
COPY src/__init__.py ./src/__init__.py
COPY src/core/__init__.py ./src/core/__init__.py
COPY config/ ./config/
COPY --from=web-builder /web/dist ./apps/web/dist

RUN useradd -m -u 10001 maya && chown -R maya:maya /app
USER maya

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["sh", "-c", "alembic upgrade head && uvicorn apps.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
