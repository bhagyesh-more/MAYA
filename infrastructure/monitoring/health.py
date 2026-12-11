"""MAYA Monitoring & Diagnostic Health Snapshot Helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict


def build_health_report(
    db_ok: bool,
    llm_providers: list,
    stt_providers: list,
    tts_providers: list,
) -> Dict[str, Any]:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "database_healthy": db_ok,
        "llm_providers": llm_providers,
        "stt_providers": stt_providers,
        "tts_providers": tts_providers,
    }
