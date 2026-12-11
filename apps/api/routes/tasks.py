"""Background Jobs, Owner Approvals, and Tool/Skill Registry Routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from apps.api.deps import AppContainer, get_container, get_current_principal, get_db_session
from apps.api.schemas import ApprovalDecisionRequest, TaskCreateRequest, ToolExecuteRequest
from security.authorization.policy import Principal
from security.permissions.engine import RiskLevel


router = APIRouter(tags=["tasks", "approvals", "tools"])


def _serialize_job(j) -> dict:
    return {
        "id": j.id,
        "job_type": j.job_type,
        "title": j.title,
        "status": j.status,
        "risk_level": j.risk_level,
        "attempts": j.attempts,
        "max_attempts": j.max_attempts,
        "idempotency_key": j.idempotency_key,
        "result": j.result_json,
        "error_message": j.error_message,
        "run_at": j.run_at.isoformat(),
        "created_at": j.created_at.isoformat(),
    }


def _serialize_approval(a) -> dict:
    return {
        "id": a.id,
        "job_id": a.job_id,
        "action_name": a.action_name,
        "risk_level": a.risk_level,
        "target_resource": a.target_resource,
        "summary": a.summary,
        "parameters": a.parameters_json,
        "status": a.status,
        "strong_confirmation_required": a.strong_confirmation_required,
        "created_at": a.created_at.isoformat(),
        "decided_at": a.decided_at.isoformat() if a.decided_at else None,
    }


@router.get("/tasks")
def list_tasks(
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    jobs = container.jobs.list_jobs(session, principal.owner_id)
    return {"tasks": [_serialize_job(j) for j in jobs]}


@router.post("/tasks")
def create_task(
    req: TaskCreateRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    try:
        job, approval = container.jobs.enqueue(
            session=session,
            principal=principal,
            job_type=req.job_type,
            title=req.title,
            payload=req.payload,
            risk_level=RiskLevel(req.risk_level),
            idempotency_key=req.idempotency_key,
            delay_seconds=req.delay_seconds,
            target_resource=req.target_resource,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {
        "task": _serialize_job(job),
        "approval": _serialize_approval(approval) if approval else None,
    }


@router.post("/tasks/process-next")
async def process_next_task(
    _principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    job = await container.jobs.process_next_due_job(session, worker_id="api-manual")
    if job is None:
        return {"processed": False, "task": None}
    return {"processed": True, "task": _serialize_job(job)}


@router.post("/tasks/{job_id}/cancel")
def cancel_task(
    job_id: str,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    job = container.jobs.cancel_job(session, principal.owner_id, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return {"task": _serialize_job(job)}


@router.get("/approvals")
def list_approvals(
    status: Optional[str] = Query(default=None),
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    rows = container.jobs.list_approvals(session, principal.owner_id, status=status)
    return {"approvals": [_serialize_approval(a) for a in rows]}


@router.post("/approvals/{approval_id}/decide")
def decide_approval(
    approval_id: str,
    req: ApprovalDecisionRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    try:
        decided = container.jobs.decide_approval(
            session=session,
            principal=principal,
            approval_id=approval_id,
            approved=req.approved,
            strong_confirmation_phrase=req.strong_confirmation_phrase,
            note=req.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if decided is None:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    return {"approval": _serialize_approval(decided)}


@router.get("/tools")
def list_tools(
    _principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
):
    return {
        "tools": container.tools.list_tools(),
        "skills": container.tools.list_skills(),
    }


@router.post("/tools/execute")
async def execute_tool(
    req: ToolExecuteRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    res = await container.tools.execute(
        tool_name=req.tool_name,
        arguments=req.arguments,
        principal=principal,
        context={
            "memory_store": container.memory,
            "db_session": session,
            "owner_id": principal.owner_id,
        },
        initiated_by_llm=False,
        owner_approved=req.owner_approved,
        strong_confirmation_verified=req.strong_confirmation_verified,
    )
    return {
        "tool_name": res.tool_name,
        "executed": res.executed,
        "approval_required": res.approval_required,
        "risk_level": int(res.decision.risk_level),
        "reason": res.decision.reason,
        "output": res.output,
        "error": res.error,
    }
