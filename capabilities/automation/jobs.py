"""MAYA Durable Background Task & Approval Queue (PostgreSQL/SQL-Backed)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from infrastructure.database.models import ApprovalRequest, BackgroundJob
from security.audit.logger import AuditEvent, AuditService
from security.authorization.policy import Principal
from security.permissions.engine import PermissionEngine, PermissionRequest, RiskLevel


JobHandler = Callable[[BackgroundJob, Session], Awaitable[Dict[str, Any]]]


class JobQueueService:
    """Durable SQL/PostgreSQL-backed background job queue with retries, idempotency, and approval gates."""

    def __init__(
        self,
        permission_engine: Optional[PermissionEngine] = None,
        audit_service: Optional[AuditService] = None,
    ):
        self.permissions = permission_engine or PermissionEngine()
        self.audit = audit_service or AuditService()
        self._handlers: Dict[str, JobHandler] = {}

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        self._handlers[job_type] = handler

    def enqueue(
        self,
        session: Session,
        principal: Principal,
        job_type: str,
        title: str,
        payload: Optional[Dict[str, Any]] = None,
        risk_level: RiskLevel = RiskLevel.LEVEL_0_READ_ONLY,
        idempotency_key: Optional[str] = None,
        delay_seconds: int = 0,
        max_attempts: int = 3,
        target_resource: Optional[str] = None,
    ) -> tuple[BackgroundJob, Optional[ApprovalRequest]]:
        """Creates a durable job, enforcing MAYA's permission engine before execution."""
        if idempotency_key:
            existing = session.scalar(
                select(BackgroundJob).where(BackgroundJob.idempotency_key == idempotency_key)
            )
            if existing is not None:
                return existing, None

        decision = self.permissions.evaluate(
            PermissionRequest(
                action_name=f"job:{job_type}",
                risk_level=risk_level,
                principal=principal,
                target_resource=target_resource,
                parameters=payload or {},
                initiated_by_llm=False,
                owner_approved=False,
            )
        )
        if decision.denied_permanently:
            self.audit.record(
                AuditEvent(
                    event_type="job_denied",
                    actor=principal.username,
                    action=f"job:{job_type}",
                    outcome="denied",
                    risk_level=int(risk_level),
                    resource=target_resource,
                    details={"reason": decision.reason},
                )
            )
            raise PermissionError(decision.reason)

        run_at = datetime.now(timezone.utc) + timedelta(seconds=max(0, delay_seconds))
        initial_status = "awaiting_approval" if (decision.requires_approval or decision.requires_strong_confirmation) else "pending"

        job = BackgroundJob(
            owner_id=principal.owner_id,
            job_type=job_type,
            title=title[:200],
            payload_json=payload or {},
            status=initial_status,
            risk_level=int(risk_level),
            idempotency_key=idempotency_key,
            max_attempts=max(1, max_attempts),
            run_at=run_at,
        )
        session.add(job)
        session.flush()

        approval: Optional[ApprovalRequest] = None
        if initial_status == "awaiting_approval":
            approval = ApprovalRequest(
                owner_id=principal.owner_id,
                job_id=job.id,
                action_name=f"job:{job_type}",
                risk_level=int(risk_level),
                target_resource=target_resource,
                summary=f"Approve background task: {title}",
                parameters_json=payload or {},
                status="pending",
                strong_confirmation_required=decision.requires_strong_confirmation,
            )
            session.add(approval)
            session.flush()

        self.audit.record(
            AuditEvent(
                event_type="job_enqueued",
                actor=principal.username,
                action=f"job:{job_type}",
                outcome=initial_status,
                risk_level=int(risk_level),
                resource=job.id,
            )
        )
        return job, approval

    def decide_approval(
        self,
        session: Session,
        principal: Principal,
        approval_id: str,
        approved: bool,
        strong_confirmation_phrase: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Optional[ApprovalRequest]:
        req = session.scalar(
            select(ApprovalRequest).where(
                ApprovalRequest.id == approval_id,
                ApprovalRequest.owner_id == principal.owner_id,
            )
        )
        if req is None or req.status != "pending":
            return req

        if approved and req.strong_confirmation_required:
            if (strong_confirmation_phrase or "").strip().upper() != "CONFIRM":
                raise ValueError("Strong confirmation phrase 'CONFIRM' required for Risk Level 3 approval.")

        req.status = "approved" if approved else "rejected"
        req.decided_at = datetime.now(timezone.utc)
        req.decision_note = note

        if req.job_id:
            job = session.get(BackgroundJob, req.job_id)
            if job is not None and job.status == "awaiting_approval":
                job.status = "pending" if approved else "canceled"
                if not approved:
                    job.error_message = "Rejected by owner."

        self.audit.record(
            AuditEvent(
                event_type="approval_decided",
                actor=principal.username,
                action=req.action_name,
                outcome=req.status,
                risk_level=req.risk_level,
                resource=req.id,
            )
        )
        session.flush()
        return req

    def cancel_job(self, session: Session, owner_id: str, job_id: str) -> Optional[BackgroundJob]:
        job = session.scalar(
            select(BackgroundJob).where(BackgroundJob.id == job_id, BackgroundJob.owner_id == owner_id)
        )
        if job is None:
            return None
        if job.status in ("pending", "awaiting_approval"):
            job.status = "canceled"
            session.flush()
        return job

    def list_jobs(self, session: Session, owner_id: str, limit: int = 50) -> List[BackgroundJob]:
        stmt = (
            select(BackgroundJob)
            .where(BackgroundJob.owner_id == owner_id)
            .order_by(BackgroundJob.created_at.desc())
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def list_approvals(self, session: Session, owner_id: str, status: Optional[str] = None) -> List[ApprovalRequest]:
        stmt = select(ApprovalRequest).where(ApprovalRequest.owner_id == owner_id)
        if status:
            stmt = stmt.where(ApprovalRequest.status == status)
        stmt = stmt.order_by(ApprovalRequest.created_at.desc())
        return list(session.scalars(stmt).all())

    async def process_next_due_job(self, session: Session, worker_id: str = "worker-1") -> Optional[BackgroundJob]:
        """Claims and executes one due pending job with retry backoff."""
        now = datetime.now(timezone.utc)
        job = session.scalar(
            select(BackgroundJob)
            .where(BackgroundJob.status == "pending", BackgroundJob.run_at <= now)
            .order_by(BackgroundJob.run_at.asc())
            .limit(1)
        )
        if job is None:
            return None

        job.status = "running"
        job.locked_by = worker_id
        job.locked_at = now
        job.attempts += 1
        session.flush()

        handler = self._handlers.get(job.job_type)
        if handler is None:
            job.status = "failed"
            job.error_message = f"No handler registered for job_type '{job.job_type}'."
            session.flush()
            return job

        try:
            result = await handler(job, session)
            job.status = "completed"
            job.result_json = result
            job.error_message = None
        except Exception as exc:
            if job.attempts < job.max_attempts:
                job.status = "pending"
                job.run_at = datetime.now(timezone.utc) + timedelta(seconds=5 * job.attempts)
                job.error_message = f"Retry scheduled after error: {exc}"
            else:
                job.status = "failed"
                job.error_message = str(exc)
        finally:
            job.locked_by = None
            job.locked_at = None
            session.flush()

        return job
