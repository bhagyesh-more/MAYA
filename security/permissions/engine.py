"""MAYA Independent Permission & Risk Evaluation Engine.

CRITICAL SECURITY INVARIANT:
Authorization lives strictly OUTSIDE the LLM.
- The model NEVER grants itself permissions.
- Memory entries NEVER function as an authorization source.
- Risk levels 0..4 govern execution, approval, strong confirmation, and prohibition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, Optional

from security.authorization.policy import Principal, is_protected_path


class RiskLevel(IntEnum):
    """Mandatory 5-tier risk classification for MAYA tool and automation actions."""
    LEVEL_0_READ_ONLY = 0
    LEVEL_1_REVERSIBLE_LOCAL = 1
    LEVEL_2_EXTERNAL_APPROVAL = 2
    LEVEL_3_SENSITIVE_CONFIRMATION = 3
    LEVEL_4_FORBIDDEN = 4


@dataclass(frozen=True)
class PermissionRequest:
    """Structured request evaluated by MAYA's independent permission engine."""
    action_name: str
    risk_level: RiskLevel
    principal: Optional[Principal]
    target_resource: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    initiated_by_llm: bool = True
    owner_approved: bool = False
    strong_confirmation_verified: bool = False
    is_forbidden_override: bool = False


@dataclass(frozen=True)
class PermissionDecision:
    """Deterministic authorization decision returned by PermissionEngine."""
    allowed: bool
    requires_approval: bool
    requires_strong_confirmation: bool
    risk_level: RiskLevel
    reason: str
    denied_permanently: bool = False


FORBIDDEN_ACTION_KEYWORDS = (
    "bypass_safeguards",
    "disable_auth",
    "modify_security_policy",
    "export_secrets",
    "raw_unrestricted_shell",
    "wipe_production_data",
)


class PermissionEngine:
    """Independent, deterministic authorization engine outside LLM control."""

    def evaluate(self, req: PermissionRequest) -> PermissionDecision:
        """Evaluates whether an action can execute immediately, needs approval, or is forbidden."""
        # 1. Require authenticated principal
        if req.principal is None:
            return PermissionDecision(
                allowed=False,
                requires_approval=False,
                requires_strong_confirmation=False,
                risk_level=req.risk_level,
                reason="Denied: unauthenticated request.",
                denied_permanently=True,
            )

        # 2. Enforce Level 4 Forbidden invariants regardless of approval flags
        action_lower = req.action_name.strip().lower()
        if (
            req.risk_level == RiskLevel.LEVEL_4_FORBIDDEN
            or req.is_forbidden_override
            or any(kw in action_lower for kw in FORBIDDEN_ACTION_KEYWORDS)
            or (req.target_resource and is_protected_path(req.target_resource))
        ):
            return PermissionDecision(
                allowed=False,
                requires_approval=False,
                requires_strong_confirmation=False,
                risk_level=RiskLevel.LEVEL_4_FORBIDDEN,
                reason=f"Forbidden (Level 4): action '{req.action_name}' targets protected security boundaries or forbidden operations.",
                denied_permanently=True,
            )

        # 3. Device companion restriction: companions cannot self-authorize Level 2/3 external/sensitive cloud ops
        if req.principal.is_device_companion and req.risk_level >= RiskLevel.LEVEL_2_EXTERNAL_APPROVAL and not req.owner_approved:
            return PermissionDecision(
                allowed=False,
                requires_approval=True,
                requires_strong_confirmation=(req.risk_level == RiskLevel.LEVEL_3_SENSITIVE_CONFIRMATION),
                risk_level=req.risk_level,
                reason="Owner approval required for Level 2+ action initiated via device companion.",
            )

        # 4. Level 0: Read-only
        if req.risk_level == RiskLevel.LEVEL_0_READ_ONLY:
            return PermissionDecision(
                allowed=True,
                requires_approval=False,
                requires_strong_confirmation=False,
                risk_level=req.risk_level,
                reason="Allowed: Level 0 read-only operation.",
            )

        # 5. Level 1: Reversible local actions (allowed for authenticated owner, logged)
        if req.risk_level == RiskLevel.LEVEL_1_REVERSIBLE_LOCAL:
            return PermissionDecision(
                allowed=True,
                requires_approval=False,
                requires_strong_confirmation=False,
                risk_level=req.risk_level,
                reason="Allowed: Level 1 reversible local action.",
            )

        # 6. Level 2: External actions requiring explicit owner approval
        if req.risk_level == RiskLevel.LEVEL_2_EXTERNAL_APPROVAL:
            if req.owner_approved:
                return PermissionDecision(
                    allowed=True,
                    requires_approval=False,
                    requires_strong_confirmation=False,
                    risk_level=req.risk_level,
                    reason="Allowed: Level 2 action explicitly approved by owner.",
                )
            return PermissionDecision(
                allowed=False,
                requires_approval=True,
                requires_strong_confirmation=False,
                risk_level=req.risk_level,
                reason=f"Approval required: Level 2 action '{req.action_name}' cannot execute without owner approval.",
            )

        # 7. Level 3: Sensitive operations requiring explicit approval + strong confirmation
        if req.risk_level == RiskLevel.LEVEL_3_SENSITIVE_CONFIRMATION:
            if req.owner_approved and req.strong_confirmation_verified:
                return PermissionDecision(
                    allowed=True,
                    requires_approval=False,
                    requires_strong_confirmation=False,
                    risk_level=req.risk_level,
                    reason="Allowed: Level 3 sensitive action verified with strong confirmation.",
                )
            return PermissionDecision(
                allowed=False,
                requires_approval=not req.owner_approved,
                requires_strong_confirmation=True,
                risk_level=req.risk_level,
                reason=f"Strong confirmation required: Level 3 sensitive action '{req.action_name}' is blocked pending owner confirmation.",
            )

        return PermissionDecision(
            allowed=False,
            requires_approval=False,
            requires_strong_confirmation=False,
            risk_level=req.risk_level,
            reason="Denied by fail-closed default.",
            denied_permanently=True,
        )
