"""MAYA Dependency-Aware Multi-Step Task Planner with Permission Verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from capabilities.tools.registry import ToolRegistry


@dataclass
class PlanStep:
    step_id: int
    description: str
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    risk_level: int = 0
    depends_on: List[int] = field(default_factory=list)


@dataclass
class TaskPlan:
    goal: str
    steps: List[PlanStep] = field(default_factory=list)
    requires_approval: bool = False
    has_forbidden_steps: bool = False
    is_valid_dag: bool = True


class TaskPlanner:
    """Decomposes multi-step goals into dependency-checked, permission-annotated DAG steps."""

    def __init__(self, tool_registry: Optional["ToolRegistry"] = None):
        self.tool_registry = tool_registry

    def _infer_tools_from_goal(self, goal: str) -> List[tuple[str, Dict[str, Any]]]:
        low = (goal or "").lower()
        inferred: List[tuple[str, Dict[str, Any]]] = []
        if any(w in low for w in ("memory", "remember", "preference")):
            if "remember" in low or "prefer" in low:
                inferred.append(("propose_memory", {"content": goal}))
            else:
                inferred.append(("search_memory", {"query": goal}))
        if any(w in low for w in ("time", "date", "today", "clock")):
            inferred.append(("get_current_datetime", {}))
        if any(w in low for w in ("note", "knowledge", "document")):
            inferred.append(("knowledge_lookup", {"query": goal}))
        if "webhook" in low:
            inferred.append(("send_external_webhook", {"target_resource": "pending_owner_url"}))
        return inferred

    def _has_cycle(self, steps: List[PlanStep]) -> bool:
        deps = {s.step_id: set(s.depends_on) for s in steps}
        visited: Dict[int, int] = {}

        def dfs(node: int) -> bool:
            state = visited.get(node, 0)
            if state == 1:
                return True
            if state == 2:
                return False
            visited[node] = 1
            for parent in deps.get(node, ()):
                if parent not in deps or dfs(parent):
                    return True
            visited[node] = 2
            return False

        return any(dfs(s.step_id) for s in steps)

    def build_plan(
        self,
        goal: str,
        requested_tools: Optional[List[str]] = None,
        explicit_steps: Optional[List[PlanStep]] = None,
    ) -> TaskPlan:
        tool_risk_map: Dict[str, int] = {}
        if self.tool_registry is not None:
            for info in self.tool_registry.list_tools():
                tool_risk_map[info["name"]] = int(info["risk_level"])

        steps: List[PlanStep] = []
        if explicit_steps:
            for s in explicit_steps:
                s.risk_level = tool_risk_map.get(s.tool_name, s.risk_level)
                steps.append(s)
        elif requested_tools:
            for idx, tool_name in enumerate(requested_tools, start=1):
                steps.append(
                    PlanStep(
                        step_id=idx,
                        description=f"Execute '{tool_name}' for goal: {goal[:60]}",
                        tool_name=tool_name,
                        risk_level=tool_risk_map.get(tool_name, 2),
                        depends_on=[idx - 1] if idx > 1 else [],
                    )
                )
        else:
            inferred = self._infer_tools_from_goal(goal)
            for idx, (tool_name, args) in enumerate(inferred, start=1):
                steps.append(
                    PlanStep(
                        step_id=idx,
                        description=f"Step {idx}: {tool_name}",
                        tool_name=tool_name,
                        arguments=args,
                        risk_level=tool_risk_map.get(tool_name, 0),
                        depends_on=[idx - 1] if idx > 1 else [],
                    )
                )

        if not steps:
            steps.append(
                PlanStep(
                    step_id=1,
                    description=f"Reason and respond to: {goal[:80]}",
                    tool_name="llm_reasoning",
                    risk_level=0,
                )
            )

        is_valid_dag = not self._has_cycle(steps)
        requires_approval = any(s.risk_level >= 2 for s in steps)
        has_forbidden = any(s.risk_level >= 4 for s in steps)

        return TaskPlan(
            goal=goal,
            steps=steps,
            requires_approval=requires_approval,
            has_forbidden_steps=has_forbidden,
            is_valid_dag=is_valid_dag,
        )
