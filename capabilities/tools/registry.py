"""MAYA Tool & Skill Registry with Schema Validation and Permission Gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from providers.llm.base import ToolSpec
from security.audit.logger import AuditEvent, AuditService
from security.authorization.policy import Principal
from security.permissions.engine import PermissionDecision, PermissionEngine, PermissionRequest, RiskLevel


ToolHandler = Callable[[Dict[str, Any], Dict[str, Any]], Awaitable[Dict[str, Any]]]


@dataclass
class RegisteredTool:
    """Registered MAYA tool or skill action."""
    name: str
    description: str
    risk_level: RiskLevel
    parameters_schema: Dict[str, Any]
    handler: ToolHandler
    skill_name: str = "core"
    required_params: List[str] = field(default_factory=list)


@dataclass
class ToolExecutionResult:
    """Outcome of attempting to execute a registered tool."""
    tool_name: str
    executed: bool
    decision: PermissionDecision
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    approval_required: bool = False


class ToolRegistry:
    """Central registry of MAYA tools & skills enforced by PermissionEngine."""

    def __init__(
        self,
        permission_engine: Optional[PermissionEngine] = None,
        audit_service: Optional[AuditService] = None,
    ):
        self._tools: Dict[str, RegisteredTool] = {}
        self._skills: Dict[str, Dict[str, Any]] = {}
        self.permissions = permission_engine or PermissionEngine()
        self.audit = audit_service or AuditService()

    def register_skill(self, name: str, description: str, version: str = "1.0.0", enabled: bool = True) -> None:
        self._skills[name] = {
            "name": name,
            "description": description,
            "version": version,
            "enabled": enabled,
        }

    def register_tool(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool
        if tool.skill_name not in self._skills:
            self.register_skill(tool.skill_name, f"Skill module: {tool.skill_name}")

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "risk_level": int(t.risk_level),
                "skill": t.skill_name,
                "parameters": t.parameters_schema,
            }
            for t in self._tools.values()
        ]

    def list_skills(self) -> List[Dict[str, Any]]:
        return list(self._skills.values())

    def to_llm_tool_specs(self, max_risk_level: RiskLevel = RiskLevel.LEVEL_2_EXTERNAL_APPROVAL) -> List[ToolSpec]:
        return [
            ToolSpec(name=t.name, description=t.description, parameters=t.parameters_schema)
            for t in self._tools.values()
            if t.risk_level <= max_risk_level
        ]

    def validate_arguments(self, tool: RegisteredTool, arguments: Dict[str, Any]) -> Optional[str]:
        if not isinstance(arguments, dict):
            return "Tool arguments must be a JSON object."
        for req in tool.required_params:
            if req not in arguments or arguments[req] in (None, ""):
                return f"Missing required parameter '{req}'."
        return None

    async def execute(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        principal: Optional[Principal],
        context: Optional[Dict[str, Any]] = None,
        initiated_by_llm: bool = True,
        owner_approved: bool = False,
        strong_confirmation_verified: bool = False,
    ) -> ToolExecutionResult:
        tool = self._tools.get(tool_name)
        if tool is None:
            decision = PermissionDecision(
                allowed=False,
                requires_approval=False,
                requires_strong_confirmation=False,
                risk_level=RiskLevel.LEVEL_4_FORBIDDEN,
                reason=f"Unknown tool '{tool_name}'.",
                denied_permanently=True,
            )
            return ToolExecutionResult(tool_name=tool_name, executed=False, decision=decision, error=decision.reason)

        validation_err = self.validate_arguments(tool, arguments)
        if validation_err:
            decision = PermissionDecision(
                allowed=False,
                requires_approval=False,
                requires_strong_confirmation=False,
                risk_level=tool.risk_level,
                reason=validation_err,
            )
            return ToolExecutionResult(tool_name=tool_name, executed=False, decision=decision, error=validation_err)

        target_resource = str(arguments.get("target_resource") or arguments.get("path") or "") or None
        decision = self.permissions.evaluate(
            PermissionRequest(
                action_name=tool.name,
                risk_level=tool.risk_level,
                principal=principal,
                target_resource=target_resource,
                parameters=arguments,
                initiated_by_llm=initiated_by_llm,
                owner_approved=owner_approved,
                strong_confirmation_verified=strong_confirmation_verified,
            )
        )

        actor = principal.username if principal else "anonymous"
        device_id = principal.device_id if principal else None

        if not decision.allowed:
            self.audit.record(
                AuditEvent(
                    event_type="tool_permission_blocked",
                    actor=actor,
                    action=tool.name,
                    outcome="approval_required" if decision.requires_approval else "denied",
                    risk_level=int(decision.risk_level),
                    resource=target_resource,
                    device_id=device_id,
                    details={"reason": decision.reason, "initiated_by_llm": initiated_by_llm},
                )
            )
            return ToolExecutionResult(
                tool_name=tool.name,
                executed=False,
                decision=decision,
                error=decision.reason,
                approval_required=decision.requires_approval or decision.requires_strong_confirmation,
            )

        try:
            output = await tool.handler(arguments, context or {})
            self.audit.record(
                AuditEvent(
                    event_type="tool_executed",
                    actor=actor,
                    action=tool.name,
                    outcome="success",
                    risk_level=int(tool.risk_level),
                    resource=target_resource,
                    device_id=device_id,
                    details={"initiated_by_llm": initiated_by_llm},
                )
            )
            return ToolExecutionResult(tool_name=tool.name, executed=True, decision=decision, output=output)
        except Exception as exc:
            self.audit.record(
                AuditEvent(
                    event_type="tool_execution_error",
                    actor=actor,
                    action=tool.name,
                    outcome="error",
                    risk_level=int(tool.risk_level),
                    resource=target_resource,
                    device_id=device_id,
                    details={"error": str(exc)},
                )
            )
            return ToolExecutionResult(
                tool_name=tool.name,
                executed=False,
                decision=decision,
                error=f"Tool execution failed: {exc}",
            )
