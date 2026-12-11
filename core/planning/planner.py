"""MAYA Task Planning & Step Decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class PlanStep:
    step_id: int
    description: str
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    risk_level: int = 0


@dataclass
class TaskPlan:
    goal: str
    steps: List[PlanStep] = field(default_factory=list)
    requires_approval: bool = False


class TaskPlanner:
    """Decomposes multi-step user goals into bounded, permission-annotated steps."""

    def build_plan(self, goal: str, requested_tools: List[str] | None = None) -> TaskPlan:
        steps: List[PlanStep] = []
        tools = requested_tools or []
        for idx, tool_name in enumerate(tools, start=1):
            steps.append(
                PlanStep(
                    step_id=idx,
                    description=f"Execute tool '{tool_name}' for goal: {goal[:60]}",
                    tool_name=tool_name,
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
        return TaskPlan(goal=goal, steps=steps)
