"""Controlled Self-Evolution, Provider Diagnostics, and Audit Routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.deps import AppContainer, get_container, get_current_principal, get_db_session
from apps.api.schemas import EvolutionProposeRequest
from infrastructure.database.models import AuditRecord
from security.authorization.policy import Principal


router = APIRouter(tags=["evolution", "audit", "providers"])


@router.get("/providers")
def provider_status(
    _principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
):
    return {
        "llm": [
            {
                "provider": h.provider,
                "model": h.model,
                "available": h.available,
                "healthy": h.healthy,
                "consecutive_failures": h.consecutive_failures,
                "avg_latency_ms": round(h.avg_latency_ms, 2),
                "last_error": h.last_error,
            }
            for h in container.llm_router.list_providers()
        ],
        "stt": container.stt_router.available_providers(),
        "tts": container.tts_router.list_available(),
    }


@router.get("/evolution/proposals")
def list_evolution_proposals(
    _principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    rows = container.evolution.list_proposals(session)
    return {
        "proposals": [
            {
                "id": p.id,
                "title": p.title,
                "gap_description": p.gap_description,
                "branch_name": p.branch_name,
                "status": p.status,
                "diff_summary": p.diff_summary,
                "risk_report": p.risk_report_json,
                "test_report": p.test_report_json,
                "created_at": p.created_at.isoformat(),
            }
            for p in rows
        ]
    }


@router.post("/evolution/proposals")
def create_evolution_proposal(
    req: EvolutionProposeRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    try:
        proposal, approval = container.evolution.propose_capability(
            session=session,
            principal=principal,
            title=req.title,
            gap_description=req.gap_description,
            target_files=req.target_files,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {
        "proposal": {
            "id": proposal.id,
            "title": proposal.title,
            "branch_name": proposal.branch_name,
            "status": proposal.status,
            "spec_markdown": proposal.spec_markdown,
            "risk_report": proposal.risk_report_json,
        },
        "approval_id": approval.id,
    }


@router.get("/audit")
def list_audit_events(
    limit: int = 50,
    _principal: Principal = Depends(get_current_principal),
    session: Session = Depends(get_db_session),
):
    rows = list(
        session.scalars(
            select(AuditRecord).order_by(AuditRecord.created_at.desc()).limit(min(200, max(1, limit)))
        ).all()
    )
    return {
        "events": [
            {
                "id": r.id,
                "event_type": r.event_type,
                "actor": r.actor,
                "action": r.action,
                "outcome": r.outcome,
                "risk_level": r.risk_level,
                "resource": r.resource,
                "device_id": r.device_id,
                "details": r.details_json,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }
