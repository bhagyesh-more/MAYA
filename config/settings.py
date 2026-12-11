"""MAYA Settings and Configuration Module.

Loads environment variables from .env, validates required parameters,
pins model and cache paths to Drive D:, and provides safe masked credential access.
"""

from pathlib import Path
import os
import sys
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        pass

# Base Project Directory (D:\Projects\MAYA)
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env if present
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    # Fall back to .env.example defaults if .env is not yet created
    EXAMPLE_ENV = BASE_DIR / ".env.example"
    if EXAMPLE_ENV.exists():
        load_dotenv(dotenv_path=EXAMPLE_ENV)

# --- Storage & Cache Configuration (Drive D:) ---
CACHE_BASE = Path(os.getenv("MAYA_CACHE_DIR", str(BASE_DIR / ".cache")))
HF_HOME = Path(os.getenv("HF_HOME", str(CACHE_BASE / "huggingface")))
TORCH_HOME = Path(os.getenv("TORCH_HOME", str(CACHE_BASE / "torch")))
CT2_DIR = Path(os.getenv("CT2_DIR", str(CACHE_BASE / "ctranslate2")))
PIPER_CACHE_DIR = Path(os.getenv("PIPER_CACHE_DIR", str(CACHE_BASE / "piper")))

# Ensure cache directories exist on Drive D:
for path in (CACHE_BASE, HF_HOME, TORCH_HOME, CT2_DIR, PIPER_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)

# Export runtime environment variables for third-party libraries
os.environ["HF_HOME"] = str(HF_HOME)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["CT2_DIR"] = str(CT2_DIR)

# --- Azure Speech Settings ---
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "centralindia")
AZURE_SPEECH_VOICE = os.getenv("AZURE_SPEECH_VOICE", "en-US-Ava:DragonHDLatestNeural")
ONLINE_TTS_ENABLED = os.getenv("ONLINE_TTS_ENABLED", "true").lower() in ("true", "1", "yes")

# --- STT (faster-whisper) Settings ---
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "4"))

# --- STT Language Mode Settings ---
VALID_STT_LANGUAGE_MODES = ("en", "auto", "hi", "mr")
DEFAULT_STT_LANGUAGE_MODE = "en"


def resolve_stt_language_mode(mode: str | None = None) -> str:
    """Normalizes and safely validates the STT language mode.

    Supported modes:
      - 'en':   Explicit English recognition (default, lowest latency, zero cross-lingual drift).
      - 'auto': Automatic language detection across Whisper's 99 languages.
      - 'hi':   Explicit Hindi recognition.
      - 'mr':   Explicit Marathi recognition.

    Returns:
      Validated mode string. Safely falls back to 'en' if invalid, empty, or unparseable.
    """
    raw = mode if mode is not None else os.getenv("MAYA_STT_LANGUAGE_MODE", DEFAULT_STT_LANGUAGE_MODE)
    if not raw or not isinstance(raw, str):
        return DEFAULT_STT_LANGUAGE_MODE
    cleaned = raw.strip().lower()
    if cleaned in VALID_STT_LANGUAGE_MODES:
        return cleaned
    return DEFAULT_STT_LANGUAGE_MODE


STT_LANGUAGE_MODE = resolve_stt_language_mode()

# --- Offline Voice Models ---
PIPER_VOICE_EN = os.getenv("PIPER_VOICE_EN", "en_US-lessac-medium")
PIPER_VOICE_HI = os.getenv("PIPER_VOICE_HI", "hi_IN-priyamvada-medium")
MMS_VOICE_MR = os.getenv("MMS_VOICE_MR", "facebook/mms-tts-mar")

# --- Conversational AI (LLM) Settings ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
CONVERSATION_MAX_TURNS = int(os.getenv("CONVERSATION_MAX_TURNS", "10"))
CONVERSATION_MAX_TOKENS = int(os.getenv("CONVERSATION_MAX_TOKENS", "150"))

# --- System Defaults ---
DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "en")
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# --- Persistent Audio Stream (Opt-in Foundation, Disabled by Default) ---
ENABLE_PERSISTENT_AUDIO_STREAM = os.getenv("MAYA_ENABLE_PERSISTENT_AUDIO", "false").lower() in ("true", "1", "yes")


def get_safe_stt_config() -> dict[str, str]:
    """Returns STT configuration metadata including language mode and model settings."""
    return {
        "model": WHISPER_MODEL,
        "device": WHISPER_DEVICE,
        "compute_type": WHISPER_COMPUTE_TYPE,
        "cpu_threads": str(WHISPER_CPU_THREADS),
        "language_mode": STT_LANGUAGE_MODE,
    }


def get_safe_azure_config() -> dict[str, str]:
    """Returns Azure Speech configuration without exposing the secret key."""
    masked_key = ""
    if AZURE_SPEECH_KEY and AZURE_SPEECH_KEY != "your_azure_speech_key_here":
        masked_key = f"{'*' * 8}{AZURE_SPEECH_KEY[-4:]}"
    else:
        masked_key = "<NOT_CONFIGURED>"
    return {
        "region": AZURE_SPEECH_REGION,
        "voice": AZURE_SPEECH_VOICE,
        "key_status": masked_key,
        "online_enabled": str(ONLINE_TTS_ENABLED),
    }


def get_safe_llm_config() -> dict[str, str]:
    """Returns LLM configuration without exposing the secret key."""
    masked_key = ""
    if GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here":
        masked_key = f"{'*' * 8}{GEMINI_API_KEY[-4:]}"
    else:
        masked_key = "<NOT_CONFIGURED>"
    return {
        "provider": "gemini",
        "model": GEMINI_MODEL,
        "key_status": masked_key,
        "max_turns": str(CONVERSATION_MAX_TURNS),
        "max_tokens": str(CONVERSATION_MAX_TOKENS),
    }


def get_cache_paths() -> dict[str, str]:
    """Returns verified local cache directory paths."""
    return {
        "base_cache": str(CACHE_BASE),
        "huggingface": str(HF_HOME),
        "torch": str(TORCH_HOME),
        "ctranslate2": str(CT2_DIR),
        "piper": str(PIPER_CACHE_DIR),
    }
