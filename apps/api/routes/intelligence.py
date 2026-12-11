"""Native Intelligence Diagnostics, Checkpoints, Planning, and Persistent Knowledge Routes."""

from __future__ import annotations

from dataclasses import asdict
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from apps.api.deps import AppContainer, get_container, get_current_principal, get_db_session
from security.authorization.policy import Principal


router = APIRouter(tags=["intelligence", "knowledge", "planning"])


class KnowledgeIngestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    content: str = Field(min_length=1, max_length=50000)
    source_uri: Optional[str] = Field(default=None, max_length=500)
    tags: List[str] = Field(default_factory=list)
    privacy_level: str = Field(default="private")


class PlanBuildRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=2000)
    requested_tools: Optional[List[str]] = None


@router.get("/intelligence/status")
def intelligence_status(
    _principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
):
    ckpts = container.checkpoints.list_checkpoints()
    providers = container.llm_router.list_providers()
    native_health = next((p for p in providers if p.provider == "maya_native"), None)
    return {
        "native_checkpoint_dir": str(container.checkpoints.root_dir),
        "configured_native_version": container.settings.maya_native_version or None,
        "default_llm_provider": container.settings.default_llm_provider,
        "allow_external_providers": container.settings.allow_external_providers,
        "native_provider_available": bool(native_health and native_health.available),
        "checkpoints_count": len(ckpts),
        "checkpoints": [asdict(c) for c in ckpts],
        "fast_path_languages": ["en", "hi", "mr"],
        "external_providers": [h.provider for h in providers if h.provider != "maya_native"],
    }


@router.post("/planning/preview")
def preview_plan(
    req: PlanBuildRequest,
    _principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
):
    plan = container.planner.build_plan(goal=req.goal, requested_tools=req.requested_tools)
    return {
        "goal": plan.goal,
        "is_valid_dag": plan.is_valid_dag,
        "requires_approval": plan.requires_approval,
        "has_forbidden_steps": plan.has_forbidden_steps,
        "steps": [asdict(s) for s in plan.steps],
    }


@router.post("/knowledge/documents")
def ingest_knowledge_document(
    req: KnowledgeIngestRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    try:
        doc = container.knowledge.ingest_document(
            session=session,
            owner_id=principal.owner_id,
            title=req.title,
            content=req.content,
            source_uri=req.source_uri,
            tags=req.tags,
            privacy_level=req.privacy_level,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": doc.id,
        "title": doc.title,
        "source_uri": doc.source_uri,
        "tags": doc.tags_json,
        "created_at": doc.created_at.isoformat(),
    }


@router.get("/knowledge/documents")
def list_knowledge_documents(
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    docs = container.knowledge.list_documents(session, principal.owner_id)
    return {
        "documents": [
            {
                "id": d.id,
                "title": d.title,
                "source_uri": d.source_uri,
                "tags": d.tags_json,
                "created_at": d.created_at.isoformat(),
            }
            for d in docs
        ]
    }


@router.get("/knowledge/search")
def search_knowledge(
    q: str = Query(min_length=1),
    limit: int = Query(default=5, ge=1, le=20),
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    hits = container.knowledge.retrieve_hybrid(session, principal.owner_id, q, limit=limit)
    return {"citations": [asdict(h) for h in hits]}
