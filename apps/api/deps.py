"""MAYA FastAPI Dependency Container, Owner Bootstrap, and Auth Guards."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.rate_limit import RateLimiter
from capabilities.automation.jobs import JobQueueService
from capabilities.evolution.pipeline import EvolutionService
from capabilities.knowledge.store import KnowledgeService
from capabilities.memory.mem0_adapter import Mem0PolicyAdapter
from capabilities.memory.policy import MemoryPolicyConfig
from capabilities.memory.store import MemoryStore
from capabilities.tools.builtin import register_builtin_tools
from capabilities.tools.registry import ToolRegistry
from capabilities.voice.pipeline import VoicePipelineService
from core.config import MayaSettings, get_settings
from core.context.language import LanguageRouter
from core.conversation.service import ConversationService
from core.planning.planner import TaskPlanner
from core.reasoning.orchestrator import MayaOrchestrator
from infrastructure.database.models import AuditRecord, EnrolledDevice, OwnerAccount, RevokedToken
from infrastructure.database.session import DatabaseManager
from intelligence.checkpoints.manager import CheckpointManager
from providers.llm.gemini import GeminiLLMProvider
from providers.llm.maya_native import MayaNativeLLMProvider
from providers.llm.openai_compat import OpenAICompatibleProvider
from providers.llm.registry import LLMRouter
from providers.stt.adapters import LocalWhisperSTTAdapter, OpenAICompatibleSTTProvider, STTRouter
from providers.tts.adapters import (
    AzureCloudTTSAdapter,
    BrowserSpeechFallbackProvider,
    PiperCloudTTSAdapter,
    TTSRouter,
)
from security.audit.logger import AuditService
from security.authentication.auth import AuthService, hash_device_token, hash_password
from security.authorization.policy import Principal
from security.permissions.engine import PermissionEngine


bearer_scheme = HTTPBearer(auto_error=False)


class AppContainer:
    """Wires MAYA's modular monolith services together."""

    def __init__(
        self,
        settings: Optional[MayaSettings] = None,
        llm_router: Optional[LLMRouter] = None,
        stt_router: Optional[STTRouter] = None,
        tts_router: Optional[TTSRouter] = None,
    ):
        self.settings = settings or get_settings()
        self.db = DatabaseManager(self.settings.database_url, echo=self.settings.db_echo)
        self.db.create_all()

        self.auth = AuthService(
            jwt_secret=self.settings.jwt_secret,
            algorithm=self.settings.jwt_algorithm,
            access_ttl_minutes=self.settings.access_token_ttl_minutes,
            refresh_ttl_days=self.settings.refresh_token_ttl_days,
        )
        self.permissions = PermissionEngine()
        self.rate_limiter = RateLimiter(self.settings.rate_limit_rpm)

        self.audit = AuditService(sink=self._persist_audit_event)
        self.lang_router = LanguageRouter(default_language=self.settings.default_language)
        self.conversations = ConversationService()
        self.memory = MemoryStore(
            MemoryPolicyConfig(default_retention_days=self.settings.memory_default_retention_days)
        )
        self.knowledge = KnowledgeService()
        self.tools = ToolRegistry(permission_engine=self.permissions, audit_service=self.audit)
        register_builtin_tools(self.tools)
        self.planner = TaskPlanner(tool_registry=self.tools)
        self.checkpoints = CheckpointManager(Path(self.settings.maya_native_checkpoint_dir))

        self.jobs = JobQueueService(permission_engine=self.permissions, audit_service=self.audit)
        self._register_default_jobs()
        self.evolution = EvolutionService(audit_service=self.audit)

        self.llm_router = llm_router or self._build_default_llm_router()
        self.stt_router = stt_router or self._build_default_stt_router()
        self.tts_router = tts_router or self._build_default_tts_router()

        self.orchestrator = MayaOrchestrator(
            llm_router=self.llm_router,
            conversation_service=self.conversations,
            memory_store=self.memory,
            knowledge_service=self.knowledge,
            tool_registry=self.tools,
            audit_service=self.audit,
            language_router=self.lang_router,
            mem0_adapter=Mem0PolicyAdapter(enabled=False),
            planner=self.planner,
        )
        self.voice_pipeline = VoicePipelineService(
            orchestrator=self.orchestrator,
            stt_router=self.stt_router,
            tts_router=self.tts_router,
        )
        self.bootstrap_owner()

    def _persist_audit_event(self, payload: dict) -> None:
        try:
            with self.db.session_scope() as session:
                session.add(
                    AuditRecord(
                        event_type=payload["event_type"],
                        actor=payload["actor"],
                        action=payload["action"],
                        outcome=payload["outcome"],
                        risk_level=int(payload.get("risk_level", 0)),
                        resource=payload.get("resource"),
                        device_id=payload.get("device_id"),
                        details_json=payload.get("details", {}),
                    )
                )
        except Exception:
            # Never crash caller if audit DB write fails
            pass

    def _register_default_jobs(self) -> None:
        async def _summarize_job(job, session: Session) -> dict:
            conv_id = job.payload_json.get("conversation_id")
            if conv_id:
                summary = self.conversations.summarize_locally(session, job.owner_id, conv_id)
                return {"conversation_id": conv_id, "summary": summary}
            return {"status": "no_conversation_id"}

        async def _memory_retention_job(job, session: Session) -> dict:
            purged = self.memory.purge_expired(session, job.owner_id)
            return {"purged_expired_memories": purged}

        async def _echo_job(job, _session: Session) -> dict:
            return {"completed": True, "payload": job.payload_json}

        self.jobs.register_handler("summarize_conversation", _summarize_job)
        self.jobs.register_handler("memory_retention_cleanup", _memory_retention_job)
        self.jobs.register_handler("reminder_ping", _echo_job)

    def _build_default_llm_router(self) -> LLMRouter:
        s = self.settings
        providers = []
        native_provider = None
        if s.maya_native_version:
            try:
                native_provider = MayaNativeLLMProvider.from_checkpoint(
                    checkpoint_dir=Path(s.maya_native_checkpoint_dir),
                    version=s.maya_native_version,
                    allow_micro_inference=s.maya_native_allow_micro,
                )
            except Exception:
                native_provider = None
        if native_provider is None:
            # Register unloaded native placeholder so health/status honestly reports unavailable state
            native_provider = MayaNativeLLMProvider(model=None, tokenizer=None, manifest=None)
        providers.append(native_provider)

        # External third-party adapters are disabled by default and never silently replace native inference.
        if s.allow_external_providers:
            providers.extend([
                GeminiLLMProvider(api_key=s.gemini_api_key, model=s.gemini_model),
                OpenAICompatibleProvider(
                    provider_id="groq",
                    base_url="https://api.groq.com/openai/v1",
                    api_key=s.groq_api_key,
                    model=s.groq_model,
                ),
                OpenAICompatibleProvider(
                    provider_id="openai",
                    base_url=s.openai_base_url,
                    api_key=s.openai_api_key,
                    model=s.openai_model,
                ),
            ])
        if s.ollama_base_url:
            providers.append(
                OpenAICompatibleProvider(
                    provider_id="ollama",
                    base_url=s.ollama_base_url.rstrip("/") + "/v1",
                    api_key="",
                    model=s.ollama_model,
                    require_api_key=False,
                )
            )
        return LLMRouter(
            providers=providers,
            default_provider=s.default_llm_provider,
            allow_external_fallback=s.allow_external_providers,
        )

    def _build_default_stt_router(self) -> STTRouter:
        s = self.settings
        providers = [
            OpenAICompatibleSTTProvider(
                provider_id="groq_whisper",
                endpoint_url="https://api.groq.com/openai/v1/audio/transcriptions",
                api_key=s.groq_api_key,
                model="whisper-large-v3-turbo",
            ),
            OpenAICompatibleSTTProvider(
                provider_id="openai_whisper",
                endpoint_url=f"{s.openai_base_url.rstrip('/')}/audio/transcriptions",
                api_key=s.openai_api_key,
                model="whisper-1",
            ),
            LocalWhisperSTTAdapter(),
        ]
        return STTRouter(providers=providers)

    def _build_default_tts_router(self) -> TTSRouter:
        s = self.settings
        providers = [
            AzureCloudTTSAdapter(
                subscription_key=s.azure_speech_key,
                region=s.azure_speech_region,
                voice_name=s.azure_speech_voice,
                enabled=s.online_tts_enabled,
            ),
            PiperCloudTTSAdapter(cache_dir=Path(s.piper_cache_dir)),
            BrowserSpeechFallbackProvider(),
        ]
        return TTSRouter(providers=providers)

    def bootstrap_owner(self) -> OwnerAccount:
        with self.db.session_scope() as session:
            owner = session.scalar(
                select(OwnerAccount).where(OwnerAccount.username == self.settings.owner_username)
            )
            if owner is None:
                pw_hash = self.settings.owner_password_hash or hash_password(self.settings.owner_password)
                owner = OwnerAccount(
                    username=self.settings.owner_username,
                    password_hash=pw_hash,
                    display_name="MAYA Owner",
                    preferred_language=self.settings.default_language,
                )
                session.add(owner)
                session.flush()
            return owner


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_db_session(container: AppContainer = Depends(get_container)) -> Iterator[Session]:
    with container.db.session_scope() as session:
        yield session


def authenticate_bearer_or_device(
    container: AppContainer,
    session: Session,
    bearer_token: Optional[str],
    device_token: Optional[str],
) -> Principal:
    # 1. Enrolled Device Companion Token
    if device_token:
        digest = hash_device_token(device_token.strip())
        dev = session.scalar(select(EnrolledDevice).where(EnrolledDevice.token_hash == digest))
        if dev is None or dev.is_revoked:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or revoked device token.")
        owner = session.get(OwnerAccount, dev.owner_id)
        if owner is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Owner not found for device.")
        dev.last_seen_at = datetime.now(timezone.utc)
        return Principal(
            owner_id=owner.id,
            username=owner.username,
            role="owner",
            device_id=dev.id,
            is_device_companion=(dev.device_type == "windows_companion"),
        )

    # 2. JWT Bearer Access Token
    if bearer_token:
        try:
            payload = container.auth.verify_token(bearer_token, expected_type="access")
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

        revoked = session.get(RevokedToken, payload.jti)
        if revoked is not None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session token has been revoked.")

        owner = session.get(OwnerAccount, payload.sub)
        if owner is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Owner account does not exist.")

        if payload.device_id:
            dev = session.get(EnrolledDevice, payload.device_id)
            if dev is None or dev.is_revoked:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Associated device was revoked.")

        return Principal(
            owner_id=owner.id,
            username=owner.username,
            role="owner",
            device_id=payload.device_id,
            session_jti=payload.jti,
            is_device_companion=False,
        )

    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")


def get_current_principal(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    x_device_token: Optional[str] = Header(default=None, alias="X-Device-Token"),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
) -> Principal:
    bearer_tok = credentials.credentials if credentials else None
    return authenticate_bearer_or_device(container, session, bearer_tok, x_device_token)
