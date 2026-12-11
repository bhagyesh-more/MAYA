"""MAYA Authorization & Protected Policy Guardrails.

Enforces single-owner identity boundaries, device revocation, and immutable
security policy boundaries that autonomous evolution or LLMs cannot alter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# Paths that autonomous evolution / tools are strictly forbidden from modifying
PROTECTED_SECURITY_PATHS = (
    "security/",
    "security\\",
    "core/config.py",
    "apps/api/deps.py",
    "infrastructure/backups/",
)


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity (never derived from LLM or memory)."""
    owner_id: str
    username: str
    role: str = "owner"
    device_id: Optional[str] = None
    session_jti: Optional[str] = None
    is_device_companion: bool = False


def is_protected_path(target_path: str | Path) -> bool:
    """Returns True if a relative or absolute path targets a protected security policy file."""
    norm = str(target_path).replace("\\", "/").lstrip("./")
    for prefix in PROTECTED_SECURITY_PATHS:
        clean_prefix = prefix.replace("\\", "/")
        if norm == clean_prefix or norm.startswith(clean_prefix) or f"/{clean_prefix}" in norm:
            return True
    return False


def assert_owner_principal(principal: Optional[Principal]) -> Principal:
    """Ensures caller is an authenticated owner principal."""
    if principal is None or principal.role != "owner":
        raise PermissionError("Owner authentication required.")
    return principal
