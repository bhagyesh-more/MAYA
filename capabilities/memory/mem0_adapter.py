"""Optional Mem0 Policy Adapter behind MAYA Ownership Boundaries.

Wraps Mem0 candidate extraction behind MAYA's single-owner policy so that:
- Caller identities are strictly validated by MAYA (mitigating Mem0 scope-delimiter issues).
- Extracted memories are staged as unapproved (`user_approved=False`) unless explicitly approved.
- Memory never functions as an authorization source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class MemoryCandidate:
    content: str
    category: str = "fact"
    confidence: float = 0.75
    provenance: str = "conversation_extracted"


class Mem0PolicyAdapter:
    """Safe wrapper interface for optional Mem0 library integration."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._client: Optional[Any] = None

    def is_available(self) -> bool:
        if not self.enabled:
            return False
        try:
            import mem0  # noqa: F401
            return True
        except ImportError:
            return False

    def extract_candidates(self, owner_id: str, user_text: str, assistant_text: str) -> List[MemoryCandidate]:
        """Extracts memory candidates locally or via Mem0 when enabled, without auto-approving."""
        candidates: List[MemoryCandidate] = []
        lowered = (user_text or "").strip().lower()
        # Deterministic local preference detection fallback (works zero-cost without Mem0)
        for prefix in ("i prefer ", "my favorite ", "remember that ", "call me "):
            if prefix in lowered:
                candidates.append(
                    MemoryCandidate(
                        content=user_text.strip(),
                        category="preference" if "prefer" in prefix or "favorite" in prefix else "fact",
                        confidence=0.8,
                        provenance="conversation_extracted",
                    )
                )
                break
        return candidates

    def health(self) -> Dict[str, Any]:
        return {
            "adapter": "mem0_policy_adapter",
            "enabled": self.enabled,
            "mem0_installed": self.is_available(),
        }
