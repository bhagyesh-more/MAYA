"""MAYA Persistent Long-Term Memory Store (PostgreSQL / SQLAlchemy + Vector Retrieval)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from capabilities.memory.policy import (
    MemoryPolicyConfig,
    VALID_CATEGORIES,
    VALID_PRIVACY_LEVELS,
    VALID_PROVENANCES,
    compute_text_embedding,
    cosine_similarity,
)
from infrastructure.database.models import MemoryItem


class MemoryStore:
    """Policy-enforced persistent memory repository owned by MAYA."""

    def __init__(self, policy: Optional[MemoryPolicyConfig] = None):
        self.policy = policy or MemoryPolicyConfig()

    def add_memory(
        self,
        session: Session,
        owner_id: str,
        content: str,
        category: str = "fact",
        provenance: str = "user_explicit",
        confidence: float = 1.0,
        privacy_level: str = "private",
        user_approved: bool = True,
        source_conversation_id: Optional[str] = None,
        retention_days: Optional[int] = None,
    ) -> MemoryItem:
        clean = (content or "").strip()
        if not clean:
            raise ValueError("Memory content cannot be empty.")
        if category not in VALID_CATEGORIES:
            raise ValueError(f"Invalid memory category '{category}'.")
        if privacy_level not in VALID_PRIVACY_LEVELS:
            raise ValueError(f"Invalid privacy level '{privacy_level}'.")
        if provenance not in VALID_PROVENANCES:
            raise ValueError(f"Invalid provenance '{provenance}'.")

        clamped_conf = max(0.0, min(1.0, float(confidence)))
        item = MemoryItem(
            owner_id=owner_id,
            category=category,
            content=clean,
            provenance=provenance,
            source_conversation_id=source_conversation_id,
            confidence=clamped_conf,
            privacy_level=privacy_level,
            user_approved=user_approved,
            is_deleted=False,
            embedding_json=compute_text_embedding(clean),
            retention_expires_at=self.policy.compute_expiry(retention_days),
        )
        session.add(item)
        session.flush()
        return item

    def list_memories(
        self,
        session: Session,
        owner_id: str,
        category: Optional[str] = None,
        approved_only: bool = False,
        include_deleted: bool = False,
        limit: int = 100,
    ) -> List[MemoryItem]:
        stmt = select(MemoryItem).where(MemoryItem.owner_id == owner_id)
        if not include_deleted:
            stmt = stmt.where(MemoryItem.is_deleted.is_(False))
        if approved_only:
            stmt = stmt.where(MemoryItem.user_approved.is_(True))
        if category:
            stmt = stmt.where(MemoryItem.category == category)
        stmt = stmt.order_by(MemoryItem.updated_at.desc()).limit(limit)
        return list(session.scalars(stmt).all())

    def update_memory(
        self,
        session: Session,
        owner_id: str,
        memory_id: str,
        content: Optional[str] = None,
        category: Optional[str] = None,
        privacy_level: Optional[str] = None,
        user_approved: Optional[bool] = None,
        confidence: Optional[float] = None,
    ) -> Optional[MemoryItem]:
        item = session.scalar(
            select(MemoryItem).where(
                MemoryItem.id == memory_id,
                MemoryItem.owner_id == owner_id,
                MemoryItem.is_deleted.is_(False),
            )
        )
        if item is None:
            return None
        if content is not None:
            clean = content.strip()
            if not clean:
                raise ValueError("Updated memory content cannot be empty.")
            item.content = clean
            item.embedding_json = compute_text_embedding(clean)
        if category is not None:
            if category not in VALID_CATEGORIES:
                raise ValueError(f"Invalid category '{category}'.")
            item.category = category
        if privacy_level is not None:
            if privacy_level not in VALID_PRIVACY_LEVELS:
                raise ValueError(f"Invalid privacy level '{privacy_level}'.")
            item.privacy_level = privacy_level
        if user_approved is not None:
            item.user_approved = user_approved
        if confidence is not None:
            item.confidence = max(0.0, min(1.0, float(confidence)))
        session.flush()
        return item

    def delete_memory(
        self,
        session: Session,
        owner_id: str,
        memory_id: str,
        hard_delete: bool = False,
    ) -> bool:
        item = session.scalar(
            select(MemoryItem).where(
                MemoryItem.id == memory_id,
                MemoryItem.owner_id == owner_id,
            )
        )
        if item is None:
            return False
        if hard_delete:
            session.delete(item)
        else:
            item.is_deleted = True
        session.flush()
        return True

    def purge_expired(self, session: Session, owner_id: str) -> int:
        now = datetime.now(timezone.utc)
        items = list(
            session.scalars(
                select(MemoryItem).where(
                    MemoryItem.owner_id == owner_id,
                    MemoryItem.retention_expires_at.is_not(None),
                    MemoryItem.retention_expires_at <= now,
                )
            ).all()
        )
        for it in items:
            session.delete(it)
        session.flush()
        return len(items)

    def retrieve_relevant(
        self,
        session: Session,
        owner_id: str,
        query: str,
        limit: int = 5,
        include_sensitive: bool = False,
    ) -> List[MemoryItem]:
        """Retrieves approved, non-expired memories ranked by vector + lexical relevance."""
        now = datetime.now(timezone.utc)
        candidates = self.list_memories(
            session=session,
            owner_id=owner_id,
            approved_only=True,
            include_deleted=False,
            limit=200,
        )
        query_vec = compute_text_embedding(query)
        query_words = set((query or "").lower().split())

        scored: List[tuple[float, MemoryItem]] = []
        for item in candidates:
            if item.retention_expires_at is not None:
                exp = item.retention_expires_at
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if exp <= now:
                    continue
            if item.privacy_level == "sensitive" and not include_sensitive:
                continue
            sim = cosine_similarity(query_vec, item.embedding_json)
            item_words = set(item.content.lower().split())
            overlap = len(query_words & item_words) / max(1, len(query_words))
            score = (sim * 0.7) + (overlap * 0.3) + (item.confidence * 0.05)
            # Preferences are always mildly boosted
            if item.category == "preference":
                score += 0.1
            scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]
