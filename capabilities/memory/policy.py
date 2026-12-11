"""MAYA Memory Policy, Vector Similarity, and Retention Governance.

CRITICAL INVARIANT:
Memory NEVER acts as an authorization source.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import math
import re
from typing import List, Optional


VALID_CATEGORIES = ("preference", "fact", "summary", "reflection")
VALID_PRIVACY_LEVELS = ("private", "standard", "sensitive")
VALID_PROVENANCES = ("user_explicit", "conversation_extracted", "assistant_proposed")


def compute_text_embedding(text: str, dims: int = 64) -> List[float]:
    """Deterministic lightweight hashed-n-gram embedding (zero external model download).

    Provides fast semantic-ish similarity locally on free-tier hosts and pairs cleanly
    with pgvector when external embedding APIs are not configured.
    """
    vec = [0.0] * dims
    tokens = re.findall(r"[\w\u0900-\u097F]+", (text or "").lower())
    if not tokens:
        return vec
    for tok in tokens:
        # Unigrams + character trigrams for fuzzy matching
        grams = [tok] + [tok[i : i + 3] for i in range(max(0, len(tok) - 2))]
        for g in grams:
            digest = hashlib.sha256(g.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % dims
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [round(v / norm, 6) for v in vec]
    return vec


def cosine_similarity(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    """Computes cosine similarity between two equal-length float vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class MemoryPolicyConfig:
    """Governs retention, privacy filtering, and approval requirements."""
    default_retention_days: int = 365
    include_sensitive_in_default_prompt: bool = False
    require_approval_for_extracted: bool = True

    def compute_expiry(self, retention_days: Optional[int] = None) -> Optional[datetime]:
        days = self.default_retention_days if retention_days is None else retention_days
        if days <= 0:
            return None
        return datetime.now(timezone.utc) + timedelta(days=days)
