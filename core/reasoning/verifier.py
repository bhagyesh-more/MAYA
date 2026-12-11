"""MAYA Response Verification & Grounding Guardrail."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional

from capabilities.knowledge.store import KnowledgeCitation
from capabilities.tools.registry import ToolRegistry
from providers.llm.base import ToolCall


_STRAY_TOKENS_RE = re.compile(r"<\|(?:bos|eos|sys|usr|ast|obs|mem|pad|tool|/tool)\|>")


@dataclass
class VerificationResult:
    cleaned_text: str
    valid_tool_calls: List[ToolCall] = field(default_factory=list)
    dropped_tool_calls: List[str] = field(default_factory=list)
    grounded_citations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    is_valid: bool = True


class ResponseVerifier:
    """Verifies model responses & structured tool calls prior to PermissionEngine & user delivery."""

    def verify(
        self,
        raw_text: str,
        tool_calls: List[ToolCall],
        tool_registry: Optional[ToolRegistry] = None,
        knowledge_hits: Optional[List[KnowledgeCitation]] = None,
    ) -> VerificationResult:
        cleaned = _STRAY_TOKENS_RE.sub("", raw_text or "").strip()
        warnings: List[str] = []
        valid_calls: List[ToolCall] = []
        dropped: List[str] = []

        known_tools = {t["name"] for t in tool_registry.list_tools()} if tool_registry is not None else None

        for tc in tool_calls or []:
            if not tc.name or not isinstance(tc.arguments, dict):
                dropped.append(str(getattr(tc, "name", "invalid")))
                warnings.append(f"Dropped malformed tool call '{getattr(tc, 'name', '')}'.")
                continue
            if known_tools is not None and tc.name not in known_tools:
                dropped.append(tc.name)
                warnings.append(f"Dropped unknown tool '{tc.name}' not registered in ToolRegistry.")
                continue
            valid_calls.append(tc)

        grounded: List[str] = []
        if knowledge_hits and cleaned:
            low = cleaned.lower()
            for k in knowledge_hits:
                words = [w for w in k.content.lower().split() if len(w) > 4][:6]
                if words and any(w in low for w in words):
                    grounded.append(k.title)

        is_valid = bool(cleaned or valid_calls)
        if not is_valid:
            warnings.append("Empty model output after verification.")

        return VerificationResult(
            cleaned_text=cleaned,
            valid_tool_calls=valid_calls,
            dropped_tool_calls=dropped,
            grounded_citations=grounded,
            warnings=warnings,
            is_valid=is_valid,
        )
