"""MAYA Execution Traces & Session State Tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import time
from typing import Any, Dict, List, Optional
import uuid


class TurnPhase(str, Enum):
    RECEIVED = "RECEIVED"
    FAST_PATH = "FAST_PATH"
    CONTEXT_ASSEMBLED = "CONTEXT_ASSEMBLED"
    PLANNING = "PLANNING"
    LLM_REASONING = "LLM_REASONING"
    RESPONSE_VERIFIED = "RESPONSE_VERIFIED"
    TOOL_EVALUATION = "TOOL_EVALUATION"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class TraceStep:
    phase: str
    detail: str
    elapsed_ms: float


@dataclass
class ExecutionTrace:
    """Observable execution trace for a single MAYA assistant turn."""
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    _start_perf: float = field(default_factory=time.perf_counter, repr=False)
    steps: List[TraceStep] = field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None
    route: str = "unknown"
    tool_events: List[Dict[str, Any]] = field(default_factory=list)

    def add_step(self, phase: TurnPhase, detail: str) -> None:
        elapsed_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 2)
        self.steps.append(TraceStep(phase=phase.value, detail=detail, elapsed_ms=elapsed_ms))

    def to_dict(self) -> Dict[str, Any]:
        total_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 2)
        return {
            "trace_id": self.trace_id,
            "started_at": self.started_at.isoformat(),
            "route": self.route,
            "provider": self.provider,
            "model": self.model,
            "total_ms": total_ms,
            "steps": [{"phase": s.phase, "detail": s.detail, "elapsed_ms": s.elapsed_ms} for s in self.steps],
            "tool_events": self.tool_events,
        }
