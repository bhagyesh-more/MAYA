"""Built-in MAYA Core Tools across Risk Levels 0..4."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from capabilities.tools.registry import RegisteredTool, ToolRegistry
from security.permissions.engine import RiskLevel


async def _tool_get_datetime(_args: Dict[str, Any], _ctx: Dict[str, Any]) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    return {
        "utc_iso": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time_utc": now.strftime("%H:%M:%S UTC"),
    }


async def _tool_search_memory(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    memory_store = ctx.get("memory_store")
    session = ctx.get("db_session")
    owner_id = ctx.get("owner_id")
    if memory_store is None or session is None or not owner_id:
        return {"matches": [], "note": "Memory store unavailable in context."}
    items = memory_store.retrieve_relevant(session, owner_id, args.get("query", ""), limit=int(args.get("limit", 5)))
    return {
        "matches": [
            {"id": m.id, "category": m.category, "content": m.content, "confidence": m.confidence}
            for m in items
        ]
    }


async def _tool_propose_memory(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    memory_store = ctx.get("memory_store")
    session = ctx.get("db_session")
    owner_id = ctx.get("owner_id")
    if memory_store is None or session is None or not owner_id:
        return {"saved": False}
    item = memory_store.add_memory(
        session=session,
        owner_id=owner_id,
        content=args["content"],
        category=args.get("category", "fact"),
        provenance="assistant_proposed",
        confidence=float(args.get("confidence", 0.85)),
        privacy_level="private",
        user_approved=False,
    )
    return {"saved": True, "memory_id": item.id, "user_approved": False}


async def _tool_knowledge_lookup(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    knowledge_store = ctx.get("knowledge_store")
    session = ctx.get("db_session")
    owner_id = ctx.get("owner_id")
    if knowledge_store is None or session is None or not owner_id:
        return {"citations": []}
    hits = knowledge_store.retrieve_hybrid(session, owner_id, args.get("query", ""), limit=int(args.get("limit", 5)))
    return {
        "citations": [
            {"document_id": h.document_id, "title": h.title, "chunk_index": h.chunk_index, "content": h.content, "score": h.score}
            for h in hits
        ]
    }


async def _tool_external_webhook(args: Dict[str, Any], _ctx: Dict[str, Any]) -> Dict[str, Any]:
    # Placeholder external action gated by Risk Level 2 approval
    return {
        "dispatched": True,
        "target_resource": args["target_resource"],
        "payload_size": len(str(args.get("payload", ""))),
    }


async def _tool_forbidden_policy_edit(_args: Dict[str, Any], _ctx: Dict[str, Any]) -> Dict[str, Any]:
    raise PermissionError("Forbidden Level 4 operation cannot execute.")


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Registers MAYA's baseline modular skills and tools."""
    registry.register_skill("core_utilities", "Read-only date, time, and status utilities")
    registry.register_skill("memory_management", "Long-term memory search and candidate staging")
    registry.register_skill("external_integrations", "Approval-gated external actions")

    registry.register_tool(
        RegisteredTool(
            name="get_current_datetime",
            description="Returns the current UTC date and time.",
            risk_level=RiskLevel.LEVEL_0_READ_ONLY,
            skill_name="core_utilities",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            handler=_tool_get_datetime,
        )
    )
    registry.register_tool(
        RegisteredTool(
            name="search_memory",
            description="Searches approved long-term user memories for relevant context.",
            risk_level=RiskLevel.LEVEL_0_READ_ONLY,
            skill_name="memory_management",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            required_params=["query"],
            handler=_tool_search_memory,
        )
    )
    registry.register_tool(
        RegisteredTool(
            name="knowledge_lookup",
            description="Searches ingested personal knowledge documents using hybrid vector and lexical retrieval.",
            risk_level=RiskLevel.LEVEL_0_READ_ONLY,
            skill_name="core_utilities",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            required_params=["query"],
            handler=_tool_knowledge_lookup,
        )
    )
    registry.register_tool(
        RegisteredTool(
            name="propose_memory",
            description="Stages a candidate memory item awaiting owner approval.",
            risk_level=RiskLevel.LEVEL_1_REVERSIBLE_LOCAL,
            skill_name="memory_management",
            parameters_schema={
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "category": {"type": "string"},
                },
                "required": ["content"],
            },
            required_params=["content"],
            handler=_tool_propose_memory,
        )
    )
    registry.register_tool(
        RegisteredTool(
            name="send_external_webhook",
            description="Sends an outbound webhook payload to an approved external URL.",
            risk_level=RiskLevel.LEVEL_2_EXTERNAL_APPROVAL,
            skill_name="external_integrations",
            parameters_schema={
                "type": "object",
                "properties": {
                    "target_resource": {"type": "string"},
                    "payload": {"type": "object"},
                },
                "required": ["target_resource"],
            },
            required_params=["target_resource"],
            handler=_tool_external_webhook,
        )
    )
    registry.register_tool(
        RegisteredTool(
            name="modify_security_policy",
            description="Forbidden administrative policy override (always blocked at Level 4).",
            risk_level=RiskLevel.LEVEL_4_FORBIDDEN,
            skill_name="core_utilities",
            parameters_schema={
                "type": "object",
                "properties": {"target_resource": {"type": "string"}},
                "required": [],
            },
            handler=_tool_forbidden_policy_edit,
        )
    )
