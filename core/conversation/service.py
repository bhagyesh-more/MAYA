"""MAYA Persistent Conversation Service backed by SQLAlchemy."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from infrastructure.database.models import Conversation, Message
from providers.llm.base import LLMMessage


class ConversationService:
    """Manages durable conversation threads, messages, and summarization."""

    def create_conversation(
        self,
        session: Session,
        owner_id: str,
        title: str = "New Conversation",
        language: str = "en",
    ) -> Conversation:
        conv = Conversation(
            owner_id=owner_id,
            title=title[:200] or "New Conversation",
            language=language,
        )
        session.add(conv)
        session.flush()
        return conv

    def get_conversation(
        self,
        session: Session,
        owner_id: str,
        conversation_id: str,
    ) -> Optional[Conversation]:
        return session.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_id == owner_id,
            )
        )

    def list_conversations(
        self,
        session: Session,
        owner_id: str,
        include_archived: bool = False,
        limit: int = 50,
    ) -> List[Conversation]:
        stmt = select(Conversation).where(Conversation.owner_id == owner_id)
        if not include_archived:
            stmt = stmt.where(Conversation.is_archived.is_(False))
        stmt = stmt.order_by(Conversation.updated_at.desc()).limit(limit)
        return list(session.scalars(stmt).all())

    def append_message(
        self,
        session: Session,
        conversation: Conversation,
        role: str,
        content: str,
        language: str = "en",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        tokens_used: Optional[int] = None,
        trace_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Message:
        msg = Message(
            conversation_id=conversation.id,
            role=role,
            content=content,
            language=language,
            provider=provider,
            model=model,
            tokens_used=tokens_used,
            trace_id=trace_id,
            metadata_json=metadata or {},
        )
        session.add(msg)
        if conversation.title == "New Conversation" and role == "user" and content.strip():
            conversation.title = content.strip()[:60]
        session.flush()
        return msg

    def get_history_as_llm_messages(
        self,
        session: Session,
        conversation_id: str,
        limit: int = 20,
    ) -> List[LLMMessage]:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        rows = list(reversed(list(session.scalars(stmt).all())))
        return [LLMMessage(role=r.role, content=r.content) for r in rows]

    def get_messages(
        self,
        session: Session,
        owner_id: str,
        conversation_id: str,
        limit: int = 100,
    ) -> List[Message]:
        conv = self.get_conversation(session, owner_id, conversation_id)
        if conv is None:
            return []
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc())
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def summarize_locally(self, session: Session, owner_id: str, conversation_id: str) -> Optional[str]:
        """Generates a deterministic concise conversation summary and persists it."""
        msgs = self.get_messages(session, owner_id, conversation_id, limit=50)
        if not msgs:
            return None
        conv = self.get_conversation(session, owner_id, conversation_id)
        if conv is None:
            return None
        user_topics = [m.content.strip()[:80] for m in msgs if m.role == "user"]
        summary = f"{len(msgs)} messages; topics: " + "; ".join(user_topics[-5:])
        conv.summary = summary
        session.flush()
        return summary

    def delete_conversation(self, session: Session, owner_id: str, conversation_id: str) -> bool:
        conv = self.get_conversation(session, owner_id, conversation_id)
        if conv is None:
            return False
        session.delete(conv)
        session.flush()
        return True
