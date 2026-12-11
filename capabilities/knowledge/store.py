"""MAYA Personal Knowledge Store (Notes & Reference Snippets)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List
import uuid


@dataclass
class KnowledgeNote:
    id: str
    title: str
    content: str
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class KnowledgeService:
    """Lightweight personal knowledge base searchable by core tools."""

    def __init__(self):
        self._notes: Dict[str, KnowledgeNote] = {}

    def add_note(self, title: str, content: str, tags: List[str] | None = None) -> KnowledgeNote:
        note = KnowledgeNote(
            id=str(uuid.uuid4()),
            title=title.strip(),
            content=content.strip(),
            tags=tags or [],
        )
        self._notes[note.id] = note
        return note

    def search(self, query: str, limit: int = 5) -> List[KnowledgeNote]:
        q = (query or "").strip().lower()
        if not q:
            return list(self._notes.values())[:limit]
        matches = [
            n
            for n in self._notes.values()
            if q in n.title.lower() or q in n.content.lower() or any(q in t.lower() for t in n.tags)
        ]
        return matches[:limit]
