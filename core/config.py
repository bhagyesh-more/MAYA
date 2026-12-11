"""MAYA Cloud-First Configuration using Pydantic Settings.

Portable across Linux containers, local Windows dev, and CI test runners.
Zero import-time filesystem side effects (unlike legacy Drive D: cache mkdir).
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MayaSettings(BaseSettings):
    """Centralized, validated settings for MAYA cloud backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Runtime Environment ---
    maya_env: str = Field(default="development", alias="MAYA_ENV")
    app_name: str = "MAYA Personal AI Assistant"
    app_version: str = "2.0.0-phase1"
    api_prefix: str = "/api/v1"
    debug: bool = Field(default=False, alias="MAYA_DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # --- Database & Persistence ---
    database_url: str = Field(
        default=f"sqlite:///{(PROJECT_ROOT / 'data' / 'maya.db').as_posix()}",
        alias="MAYA_DATABASE_URL",
    )
    db_echo: bool = Field(default=False, alias="MAYA_DB_ECHO")

    # --- Authentication & Security (Single Owner Initially) ---
    owner_username: str = Field(default="owner", alias="MAYA_OWNER_USERNAME")
    owner_password: str = Field(default="change-me-in-env", alias="MAYA_OWNER_PASSWORD")
    owner_password_hash: Optional[str] = Field(default=None, alias="MAYA_OWNER_PASSWORD_HASH")
    jwt_secret: str = Field(
        default="dev-insecure-jwt-secret-change-in-production-32chars",
        alias="MAYA_JWT_SECRET",
    )
    jwt_algorithm: str = "HS256"
    access_token_ttl_minutes: int = Field(default=60, alias="MAYA_ACCESS_TOKEN_TTL_MINUTES")
    refresh_token_ttl_days: int = Field(default=14, alias="MAYA_REFRESH_TOKEN_TTL_DAYS")
    rate_limit_rpm: int = Field(default=120, alias="MAYA_RATE_LIMIT_RPM")
    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000",
        alias="MAYA_ALLOWED_ORIGINS",
    )

    # --- LLM Providers (Native Independent Default; External Adapters Disabled) ---
    default_llm_provider: str = Field(default="maya_native", alias="MAYA_DEFAULT_LLM_PROVIDER")
    allow_external_providers: bool = Field(default=False, alias="MAYA_ALLOW_EXTERNAL_PROVIDERS")
    maya_native_checkpoint_dir: str = Field(
        default=str(PROJECT_ROOT / "data" / "checkpoints"),
        alias="MAYA_NATIVE_CHECKPOINT_DIR",
    )
    maya_native_version: str = Field(default="", alias="MAYA_NATIVE_VERSION")
    maya_native_allow_micro: bool = Field(default=False, alias="MAYA_NATIVE_ALLOW_MICRO")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL")
    ollama_base_url: str = Field(default="", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.2", alias="OLLAMA_MODEL")

    # --- Conversation & Memory ---
    conversation_max_turns: int = Field(default=20, alias="CONVERSATION_MAX_TURNS")
    conversation_max_tokens: int = Field(default=512, alias="CONVERSATION_MAX_TOKENS")
    default_language: str = Field(default="en", alias="DEFAULT_LANGUAGE")
    memory_default_retention_days: int = Field(default=365, alias="MAYA_MEMORY_RETENTION_DAYS")

    # --- Voice (STT / TTS) ---
    stt_provider: str = Field(default="auto", alias="MAYA_STT_PROVIDER")
    tts_provider: str = Field(default="auto", alias="MAYA_TTS_PROVIDER")
    stt_language_mode: str = Field(default="en", alias="MAYA_STT_LANGUAGE_MODE")
    azure_speech_key: str = Field(default="", alias="AZURE_SPEECH_KEY")
    azure_speech_region: str = Field(default="centralindia", alias="AZURE_SPEECH_REGION")
    azure_speech_voice: str = Field(default="en-US-Ava:DragonHDLatestNeural", alias="AZURE_SPEECH_VOICE")
    online_tts_enabled: bool = Field(default=True, alias="ONLINE_TTS_ENABLED")
    piper_cache_dir: str = Field(
        default=str(PROJECT_ROOT / ".cache" / "piper"),
        alias="PIPER_CACHE_DIR",
    )

    # --- Background Worker & Sandbox ---
    worker_poll_interval_sec: float = Field(default=2.0, alias="MAYA_WORKER_POLL_INTERVAL")
    sandbox_workspace_dir: str = Field(
        default=str(PROJECT_ROOT / "data" / "sandbox"),
        alias="MAYA_SANDBOX_DIR",
    )

    @field_validator("default_language")
    @classmethod
    def _validate_lang(cls, v: str) -> str:
        clean = (v or "en").strip().lower()
        return clean if clean in ("en", "hi", "mr") else "en"

    def cors_origins_list(self) -> List[str]:
        """Returns parsed CORS origins list."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def is_postgres(self) -> bool:
        """True if configured database URL points to PostgreSQL."""
        return self.database_url.startswith("postgres")


@lru_cache(maxsize=1)
def get_settings() -> MayaSettings:
    """Cached settings accessor."""
    return MayaSettings()
