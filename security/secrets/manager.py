"""MAYA Secret Isolation and Redaction Utilities."""

from __future__ import annotations

import os
import re
from typing import Dict, Iterable, Optional


PLACEHOLDER_VALUES = {
    "",
    "your_gemini_api_key_here",
    "your_azure_speech_key_here",
    "your_region_here",
    "change-me-in-env",
    "<NOT_CONFIGURED>",
}

SENSITIVE_ENV_KEYS = {
    "MAYA_JWT_SECRET",
    "MAYA_OWNER_PASSWORD",
    "MAYA_OWNER_PASSWORD_HASH",
    "MAYA_DATABASE_URL",
    "DATABASE_URL",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "GROQ_API_KEY",
    "AZURE_SPEECH_KEY",
    "DEEPGRAM_API_KEY",
}

_TOKEN_PATTERNS = [
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(sk-[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(gsk_[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(eyJ[0-9A-Za-z\-_]+\.eyJ[0-9A-Za-z\-_]+\.[0-9A-Za-z\-_]+)"),
]


def is_configured_secret(value: Optional[str], min_length: int = 8) -> bool:
    """Returns True only when a secret looks genuinely configured (non-placeholder)."""
    if not value:
        return False
    clean = value.strip()
    if clean in PLACEHOLDER_VALUES:
        return False
    return len(clean) >= min_length


def mask_secret(value: Optional[str]) -> str:
    """Masks a secret for safe diagnostic display."""
    if not is_configured_secret(value, min_length=4):
        return "<NOT_CONFIGURED>"
    clean = value.strip()  # type: ignore[union-attr]
    return f"{'*' * 8}{clean[-4:]}"


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redacts known secrets and common API key/JWT patterns from log or error text."""
    if not text:
        return text
    out = text
    for sec in extra_secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    for key in SENSITIVE_ENV_KEYS:
        val = os.getenv(key)
        if val and len(val) >= 6:
            out = out.replace(val, "[REDACTED]")
    for pat in _TOKEN_PATTERNS:
        out = pat.sub("[REDACTED_TOKEN]", out)
    return out


def build_sandbox_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Constructs a scrubbed environment dictionary for sandboxed subprocesses.

    Guarantees that parent API keys, database URLs, and JWT secrets are NEVER inherited.
    """
    safe_keys = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL", "PYTHONPATH")
    env: Dict[str, str] = {}
    for k in safe_keys:
        if k in os.environ:
            env[k] = os.environ[k]
    env["MAYA_SANDBOX"] = "1"
    if extra_env:
        for k, v in extra_env.items():
            if k.upper() not in SENSITIVE_ENV_KEYS:
                env[k] = v
    return env
