"""Long-Term Memory Management Routes (Create, Search, Correct, Approve, Delete, Retention)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from apps.api.deps import AppContainer, get_container, get_current_principal, get_db_session
from apps.api.schemas import MemoryCreateRequest, MemoryUpdateRequest
from security.audit.logger import AuditEvent
from security.authorization.policy import Principal


router = APIRouter(tags=["memory"])


def _serialize_memory(m) -> dict:
    return {
        "id": m.id,
        "category": m.category,
        "content": m.content,
        "provenance": m.provenance,
        "confidence": m.confidence,
        "privacy_level": m.privacy_level,
        "user_approved": m.user_approved,
        "retention_expires_at": m.retention_expires_at.isoformat() if m.retention_expires_at else None,
        "created_at": m.created_at.isoformat(),
        "updated_at": m.updated_at.isoformat(),
    }


@router.get("/memory")
def list_memories(
    category: Optional[str] = Query(default=None),
    approved_only: bool = Query(default=False),
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    items = container.memory.list_memories(
        session=session,
        owner_id=principal.owner_id,
        category=category,
        approved_only=approved_only,
    )
    return {"memories": [_serialize_memory(m) for m in items]}


@router.get("/memory/search")
def search_memories(
    q: str = Query(min_length=1),
    limit: int = Query(default=5, ge=1, le=50),
    include_sensitive: bool = Query(default=False),
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    items = container.memory.retrieve_relevant(
        session=session,
        owner_id=principal.owner_id,
        query=q,
        limit=limit,
        include_sensitive=include_sensitive,
    )
    return {"memories": [_serialize_memory(m) for m in items]}


@router.post("/memory")
def create_memory(
    req: MemoryCreateRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    try:
        item = container.memory.add_memory(
            session=session,
            owner_id=principal.owner_id,
            content=req.content,
            category=req.category,
            provenance="user_explicit",
            confidence=req.confidence,
            privacy_level=req.privacy_level,
            user_approved=req.user_approved,
            retention_days=req.retention_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    container.audit.record(
        AuditEvent(
            event_type="memory_created",
            actor=principal.username,
            action="create_memory",
            outcome="success",
            resource=item.id,
        )
    )
    return _serialize_memory(item)


@router.patch("/memory/{memory_id}")
def update_memory(
    memory_id: str,
    req: MemoryUpdateRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    try:
        item = container.memory.update_memory(
            session=session,
            owner_id=principal.owner_id,
            memory_id=memory_id,
            content=req.content,
            category=req.category,
            privacy_level=req.privacy_level,
            user_approved=req.user_approved,
            confidence=req.confidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    return _serialize_memory(item)


@router.delete("/memory/{memory_id}")
def delete_memory(
    memory_id: str,
    hard: bool = Query(default=False),
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    ok = container.memory.delete_memory(session, principal.owner_id, memory_id, hard_delete=hard)
    if not ok:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    container.audit.record(
        AuditEvent(
            event_type="memory_deleted",
            actor=principal.username,
            action="delete_memory",
            outcome="success",
            resource=memory_id,
            details={"hard_delete": hard},
        )
    )
    return {"deleted": True, "memory_id": memory_id}


@router.post("/memory/purge-expired")
def purge_expired_memories(
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    count = container.memory.purge_expired(session, principal.owner_id)
    return {"purged_count": count}
