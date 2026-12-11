"""MAYA Cloud FastAPI Application Factory and Background Worker Lifespan."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from apps.api.deps import AppContainer
from apps.api.rate_limit import rate_limit_dependency
from apps.api.routes import auth, chat, evolution, intelligence, memory, tasks, voice
from core.config import MayaSettings, get_settings
from providers.llm.registry import LLMRouter
from providers.stt.adapters import STTRouter
from providers.tts.adapters import TTSRouter


logger = logging.getLogger("MAYA.API")


async def _background_worker_loop(container: AppContainer, stop_event: asyncio.Event) -> None:
    while not stop_event.is_set():
        try:
            with container.db.session_scope() as session:
                await container.jobs.process_next_due_job(session, worker_id="cloud-worker")
        except Exception as exc:
            logger.debug(f"Background worker tick error: {exc}")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=container.settings.worker_poll_interval_sec)
        except asyncio.TimeoutError:
            pass


def create_app(
    settings: Optional[MayaSettings] = None,
    llm_router: Optional[LLMRouter] = None,
    stt_router: Optional[STTRouter] = None,
    tts_router: Optional[TTSRouter] = None,
    enable_background_worker: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()
    container = AppContainer(
        settings=cfg,
        llm_router=llm_router,
        stt_router=stt_router,
        tts_router=tts_router,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop_event = asyncio.Event()
        worker_task = None
        if enable_background_worker and cfg.maya_env != "test":
            worker_task = asyncio.create_task(_background_worker_loop(container, stop_event))
        try:
            yield
        finally:
            stop_event.set()
            if worker_task is not None:
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        lifespan=lifespan,
    )
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception):
        logger.error(f"Unhandled API error: {exc}")
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "service": "maya-cloud",
            "version": cfg.app_version,
        }

    @app.get("/ready")
    def ready():
        db_ok = container.db.health_check()
        return {
            "ready": db_ok,
            "database": "ok" if db_ok else "unavailable",
        }

    deps = [Depends(rate_limit_dependency)]
    app.include_router(auth.router, prefix=cfg.api_prefix, dependencies=deps)
    app.include_router(chat.router, prefix=cfg.api_prefix, dependencies=deps)
    app.include_router(voice.router, prefix=cfg.api_prefix, dependencies=deps)
    app.include_router(memory.router, prefix=cfg.api_prefix, dependencies=deps)
    app.include_router(tasks.router, prefix=cfg.api_prefix, dependencies=deps)
    app.include_router(evolution.router, prefix=cfg.api_prefix, dependencies=deps)
    app.include_router(intelligence.router, prefix=cfg.api_prefix, dependencies=deps)

    # Serve compiled PWA bundle when present
    web_dist = Path(__file__).resolve().parent.parent / "web" / "dist"
    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="maya_pwa")

    return app


app = create_app()
