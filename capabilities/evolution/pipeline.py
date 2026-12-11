"""MAYA Controlled Self-Evolution Pipeline.

Implements the mandatory 10-step governed evolution lifecycle:
1. Detect capability gap
2. Propose feature
3. Generate specification
4. Create isolated branch/worktree plan
5. Implement in isolation
6. Run tests
7. Run security checks (strictly forbidding changes to protected security modules)
8. Produce diff and risk report
9. Obtain explicit owner approval
10. Deploy versioned release with rollback

CRITICAL INVARIANT:
Authentication, authorization, secrets, audit, recovery, and protected security
policies can NEVER be autonomously modified.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from infrastructure.database.models import ApprovalRequest, EvolutionProposal
from security.audit.logger import AuditEvent, AuditService
from security.authorization.policy import Principal, is_protected_path
from security.permissions.engine import RiskLevel


class EvolutionService:
    """Manages safe, isolated, owner-approved capability proposals."""

    def __init__(self, audit_service: Optional[AuditService] = None):
        self.audit = audit_service or AuditService()

    def propose_capability(
        self,
        session: Session,
        principal: Principal,
        title: str,
        gap_description: str,
        target_files: Optional[List[str]] = None,
    ) -> tuple[EvolutionProposal, ApprovalRequest]:
        """Creates an isolated evolution proposal and requires explicit owner approval."""
        files = target_files or []
        protected_hits = [f for f in files if is_protected_path(f)]
        if protected_hits:
            self.audit.record(
                AuditEvent(
                    event_type="evolution_blocked_protected_path",
                    actor=principal.username,
                    action="propose_capability",
                    outcome="denied",
                    risk_level=int(RiskLevel.LEVEL_4_FORBIDDEN),
                    resource=",".join(protected_hits),
                )
            )
            raise PermissionError(
                f"Evolution cannot target protected security paths: {protected_hits}"
            )

        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "capability"
        branch_name = f"evolution/{slug}"
        spec_md = (
            f"# Evolution Spec: {title}\n\n"
            f"## Capability Gap\n{gap_description}\n\n"
            f"## Isolation Plan\n"
            f"- Branch/Worktree: `{branch_name}`\n"
            f"- Target Files: {files or ['TBD in capabilities/tools/']}\n"
            f"- Protected Paths Checked: PASS (0 protected paths touched)\n"
        )
        risk_report = {
            "risk_level": int(RiskLevel.LEVEL_3_SENSITIVE_CONFIRMATION),
            "protected_paths_touched": [],
            "requires_owner_approval": True,
            "rollback_strategy": f"git revert / checkout prior release tag before merging {branch_name}",
        }

        proposal = EvolutionProposal(
            title=title[:200],
            gap_description=gap_description,
            spec_markdown=spec_md,
            branch_name=branch_name,
            status="awaiting_approval",
            diff_summary="Isolated branch staged; awaiting tests & owner approval.",
            risk_report_json=risk_report,
            test_report_json={"status": "pending_isolated_run"},
        )
        session.add(proposal)
        session.flush()

        approval = ApprovalRequest(
            owner_id=principal.owner_id,
            job_id=None,
            action_name=f"evolution:{branch_name}",
            risk_level=int(RiskLevel.LEVEL_3_SENSITIVE_CONFIRMATION),
            target_resource=branch_name,
            summary=f"Approve controlled self-evolution proposal: {title}",
            parameters_json={"proposal_id": proposal.id, "target_files": files},
            status="pending",
            strong_confirmation_required=True,
        )
        session.add(approval)
        session.flush()

        self.audit.record(
            AuditEvent(
                event_type="evolution_proposed",
                actor=principal.username,
                action="propose_capability",
                outcome="awaiting_approval",
                risk_level=int(RiskLevel.LEVEL_3_SENSITIVE_CONFIRMATION),
                resource=proposal.id,
            )
        )
        return proposal, approval

    def record_verification(
        self,
        session: Session,
        proposal_id: str,
        diff_summary: str,
        test_report: Dict[str, Any],
        touched_files: List[str],
    ) -> Optional[EvolutionProposal]:
        proposal = session.get(EvolutionProposal, proposal_id)
        if proposal is None:
            return None
        protected_hits = [f for f in touched_files if is_protected_path(f)]
        if protected_hits:
            proposal.status = "rejected"
            proposal.risk_report_json = {
                **proposal.risk_report_json,
                "protected_paths_touched": protected_hits,
                "security_check": "FAILED",
            }
            session.flush()
            raise PermissionError(f"Security check failed: protected paths modified: {protected_hits}")

        proposal.diff_summary = diff_summary
        proposal.test_report_json = test_report
        proposal.risk_report_json = {**proposal.risk_report_json, "security_check": "PASSED"}
        proposal.status = "awaiting_approval"
        session.flush()
        return proposal

    def list_proposals(self, session: Session) -> List[EvolutionProposal]:
        return list(
            session.scalars(
                select(EvolutionProposal).order_by(EvolutionProposal.created_at.desc())
            ).all()
        )
