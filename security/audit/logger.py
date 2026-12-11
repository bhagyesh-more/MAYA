"""MAYA Structured Security Audit Logger."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from typing import Any, Callable, Dict, List, Optional

from security.secrets.manager import redact_secrets

audit_log = logging.getLogger("MAYA.Audit")


@dataclass(frozen=True)
class AuditEvent:
    """Immutable structured security or operational audit event."""
    event_type: str
    actor: str
    action: str
    outcome: str
    risk_level: int = 0
    resource: Optional[str] = None
    device_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_safe_dict(self) -> Dict[str, Any]:
        """Serializes the event with automatic secret redaction."""
        safe_details = json.loads(redact_secrets(json.dumps(self.details, default=str)))
        return {
            "timestamp": self.timestamp.isoformat(),
            "event_type": self.event_type,
            "actor": self.actor,
            "action": self.action,
            "outcome": self.outcome,
            "risk_level": self.risk_level,
            "resource": self.resource,
            "device_id": self.device_id,
            "details": safe_details,
        }


class AuditService:
    """Records audit events to structured logs and an optional persistence sink."""

    def __init__(self, sink: Optional[Callable[[Dict[str, Any]], None]] = None):
        self._sink = sink
        self._in_memory_buffer: List[Dict[str, Any]] = []

    def set_sink(self, sink: Callable[[Dict[str, Any]], None]) -> None:
        self._sink = sink

    def record(self, event: AuditEvent) -> Dict[str, Any]:
        payload = event.to_safe_dict()
        self._in_memory_buffer.append(payload)
        if len(self._in_memory_buffer) > 500:
            self._in_memory_buffer = self._in_memory_buffer[-500:]
        audit_log.info(json.dumps(payload))
        if self._sink is not None:
            try:
                self._sink(payload)
            except Exception as exc:
                audit_log.error(f"Audit sink failed: {redact_secrets(str(exc))}")
        return payload

    def recent_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        return list(reversed(self._in_memory_buffer[-limit:]))
