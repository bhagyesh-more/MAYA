"""MAYA Persistent Knowledge Acquisition, Chunking, and Hybrid Retrieval Store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import re
from typing import Dict, List, Optional
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from capabilities.memory.policy import compute_text_embedding, cosine_similarity
from infrastructure.database.models import KnowledgeChunk, KnowledgeDocument


@dataclass
class KnowledgeNote:
    id: str
    title: str
    content: str
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class KnowledgeCitation:
    document_id: str
    title: str
    source_uri: Optional[str]
    chunk_index: int
    content: str
    score: float


def chunk_text(text: str, chunk_chars: int = 450, overlap_chars: int = 80) -> List[str]:
    """Splits document text into overlapping semantic-friendly chunks."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [clean]
    chunks: List[str] = []
    start = 0
    step = max(50, chunk_chars - overlap_chars)
    while start < len(clean):
        piece = clean[start : start + chunk_chars].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_chars >= len(clean):
            break
        start += step
    return chunks


class KnowledgeService:
    """Persistent knowledge ingestion and hybrid (vector + lexical) retrieval service."""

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

    def ingest_document(
        self,
        session: Session,
        owner_id: str,
        title: str,
        content: str,
        source_uri: Optional[str] = None,
        tags: Optional[List[str]] = None,
        privacy_level: str = "private",
        chunk_chars: int = 450,
    ) -> KnowledgeDocument:
        clean_title = (title or "").strip()[:240]
        clean_content = (content or "").strip()
        if not clean_title or not clean_content:
            raise ValueError("Knowledge document title and content cannot be empty.")

        digest = hashlib.sha256(clean_content.encode("utf-8")).hexdigest()
        existing = session.scalar(
            select(KnowledgeDocument).where(
                KnowledgeDocument.owner_id == owner_id,
                KnowledgeDocument.content_hash == digest,
            )
        )
        if existing is not None:
            return existing

        doc = KnowledgeDocument(
            owner_id=owner_id,
            title=clean_title,
            source_uri=source_uri,
            content_hash=digest,
            tags_json=tags or [],
            privacy_level=privacy_level,
        )
        session.add(doc)
        session.flush()

        for idx, piece in enumerate(chunk_text(clean_content, chunk_chars=chunk_chars)):
            session.add(
                KnowledgeChunk(
                    document_id=doc.id,
                    owner_id=owner_id,
                    chunk_index=idx,
                    content=piece,
                    token_count=len(piece.split()),
                    embedding_json=compute_text_embedding(piece),
                )
            )
        session.flush()
        return doc

    def list_documents(self, session: Session, owner_id: str, limit: int = 50) -> List[KnowledgeDocument]:
        stmt = (
            select(KnowledgeDocument)
            .where(KnowledgeDocument.owner_id == owner_id)
            .order_by(KnowledgeDocument.created_at.desc())
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def delete_document(self, session: Session, owner_id: str, document_id: str) -> bool:
        doc = session.scalar(
            select(KnowledgeDocument).where(
                KnowledgeDocument.id == document_id,
                KnowledgeDocument.owner_id == owner_id,
            )
        )
        if doc is None:
            return False
        session.delete(doc)
        session.flush()
        return True

    def retrieve_hybrid(
        self,
        session: Session,
        owner_id: str,
        query: str,
        limit: int = 5,
    ) -> List[KnowledgeCitation]:
        q_clean = (query or "").strip()
        if not q_clean:
            return []
        q_vec = compute_text_embedding(q_clean)
        q_terms = set(re.findall(r"[\w\u0900-\u097F]+", q_clean.lower()))

        rows = list(
            session.execute(
                select(KnowledgeChunk, KnowledgeDocument)
                .join(KnowledgeDocument, KnowledgeChunk.document_id == KnowledgeDocument.id)
                .where(KnowledgeChunk.owner_id == owner_id)
            ).all()
        )
        scored: List[KnowledgeCitation] = []
        for chunk, doc in rows:
            vec_sim = cosine_similarity(q_vec, chunk.embedding_json)
            c_terms = set(re.findall(r"[\w\u0900-\u097F]+", (chunk.content + " " + doc.title).lower()))
            lex = len(q_terms & c_terms) / max(1, len(q_terms))
            score = round((vec_sim * 0.6) + (lex * 0.4), 4)
            if score > 0.05:
                scored.append(
                    KnowledgeCitation(
                        document_id=doc.id,
                        title=doc.title,
                        source_uri=doc.source_uri,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        score=score,
                    )
                )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:limit]
