"""MAYA Central Core Orchestrator — Coordinates Identity, Memory, Reasoning, Tools, and Security."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from capabilities.knowledge.store import KnowledgeService
from capabilities.memory.mem0_adapter import Mem0PolicyAdapter
from capabilities.memory.store import MemoryStore
from capabilities.tools.registry import ToolRegistry
from core.context.assembler import ContextAssembler, MemorySnippet
from core.context.language import LanguageRouter
from core.conversation.service import ConversationService
from core.identity.profile import MayaIdentity
from core.planning.planner import TaskPlanner
from core.reasoning.fast_path import FastPathRouter
from core.reasoning.verifier import ResponseVerifier
from core.state.trace import ExecutionTrace, TurnPhase
from infrastructure.database.models import ApprovalRequest
from providers.llm.base import LLMMessage
from providers.llm.registry import LLMRouter
from security.audit.logger import AuditEvent, AuditService
from security.authorization.policy import Principal
from src.core.conversation import clean_spoken_text


@dataclass
class OrchestratorResponse:
    conversation_id: str
    user_message_id: str
    assistant_message_id: str
    response_text: str
    spoken_text: str
    language: str
    route: str
    provider: str
    model: str
    tokens_used: Optional[int]
    trace: Dict[str, Any]
    pending_approvals: List[Dict[str, Any]] = field(default_factory=list)
    should_stop_audio: bool = False
    should_clear_history: bool = False


class MayaOrchestrator:
    """Cloud-first central intelligence orchestrator for MAYA."""

    def __init__(
        self,
        llm_router: LLMRouter,
        conversation_service: Optional[ConversationService] = None,
        memory_store: Optional[MemoryStore] = None,
        knowledge_service: Optional[KnowledgeService] = None,
        tool_registry: Optional[ToolRegistry] = None,
        audit_service: Optional[AuditService] = None,
        language_router: Optional[LanguageRouter] = None,
        identity: Optional[MayaIdentity] = None,
        mem0_adapter: Optional[Mem0PolicyAdapter] = None,
        planner: Optional[TaskPlanner] = None,
        verifier: Optional[ResponseVerifier] = None,
    ):
        self.llm = llm_router
        self.conversations = conversation_service or ConversationService()
        self.memory = memory_store or MemoryStore()
        self.knowledge = knowledge_service or KnowledgeService()
        self.tools = tool_registry or ToolRegistry()
        self.audit = audit_service or AuditService()
        self.lang_router = language_router or LanguageRouter()
        self.identity = identity or MayaIdentity()
        self.assembler = ContextAssembler(self.identity)
        self.fast_path = FastPathRouter(self.lang_router)
        self.mem0 = mem0_adapter or Mem0PolicyAdapter(enabled=False)
        self.planner = planner or TaskPlanner(tool_registry=self.tools)
        self.verifier = verifier or ResponseVerifier()

    async def process_turn(
        self,
        session: Session,
        principal: Principal,
        user_text: str,
        conversation_id: Optional[str] = None,
        language: str = "en",
        voice_mode: bool = False,
        preferred_provider: Optional[str] = None,
        max_tokens: int = 512,
    ) -> OrchestratorResponse:
        trace = ExecutionTrace()
        trace.add_step(TurnPhase.RECEIVED, f"Received input ({len(user_text)} chars)")
        norm_lang = self.lang_router.normalize_language_code(language)

        # 1. Resolve or create persistent conversation
        conv = None
        if conversation_id:
            conv = self.conversations.get_conversation(session, principal.owner_id, conversation_id)
        if conv is None:
            conv = self.conversations.create_conversation(session, principal.owner_id, language=norm_lang)

        user_msg = self.conversations.append_message(
            session=session,
            conversation=conv,
            role="user",
            content=user_text.strip(),
            language=norm_lang,
            trace_id=trace.trace_id,
        )

        # 2. Try deterministic fast path first
        available_providers = [h.provider for h in self.llm.list_providers() if h.available]
        active_provider_label = available_providers[0] if available_providers else "offline_fallback"
        fast_res = self.fast_path.try_handle(
            text=user_text,
            language=norm_lang,
            active_llm_provider=active_provider_label,
            voice_available=True,
        )

        pending_approvals: List[Dict[str, Any]] = []
        should_stop_audio = False
        should_clear_history = False

        if fast_res is not None:
            trace.route = f"fast_path:{fast_res.command_type}"
            trace.provider = "maya_fast_path"
            trace.model = "deterministic-v2"
            trace.add_step(TurnPhase.FAST_PATH, f"Matched {fast_res.command_type}")
            reply_text = fast_res.response_text
            tokens_used = 0
            should_stop_audio = fast_res.should_stop_audio
            should_clear_history = fast_res.should_clear_history
            if should_clear_history:
                conv.summary = None
        else:
            # 3. Assemble Context (History + Approved Memories)
            history = self.conversations.get_history_as_llm_messages(session, conv.id, limit=20)
            # Exclude the just-appended user message from history tail because assembler appends user_text
            if history and history[-1].role == "user" and history[-1].content == user_text.strip():
                history = history[:-1]

            recalled = self.memory.retrieve_relevant(session, principal.owner_id, user_text, limit=5)
            snippets = [
                MemorySnippet(
                    id=m.id,
                    category=m.category,
                    content=m.content,
                    confidence=m.confidence,
                    provenance=m.provenance,
                )
                for m in recalled
            ]
            knowledge_hits = self.knowledge.retrieve_hybrid(session, principal.owner_id, user_text, limit=3)
            messages = self.assembler.build_messages(
                user_text=user_text.strip(),
                history=history,
                memories=snippets,
                knowledge=knowledge_hits,
                conversation_summary=conv.summary,
                language=norm_lang,
                voice_mode=voice_mode,
            )
            trace.add_step(
                TurnPhase.CONTEXT_ASSEMBLED,
                f"Injected {len(snippets)} memories, {len(knowledge_hits)} knowledge citations, {len(history)} history msgs",
            )

            # 3b. Task Planning & Risk Pre-Classification
            plan = self.planner.build_plan(goal=user_text.strip())
            if plan.steps:
                trace.add_step(
                    TurnPhase.PLANNING,
                    f"Planned {len(plan.steps)} step(s), dag_valid={plan.is_valid_dag}, requires_approval={plan.requires_approval}",
                )

            # 4. Call LLM Router with tool declarations
            tool_specs = self.tools.to_llm_tool_specs()
            llm_resp = await self.llm.generate(
                messages=messages,
                preferred_provider=preferred_provider,
                max_tokens=max_tokens,
                tools=tool_specs if tool_specs else None,
            )
            trace.route = "llm_reasoning"
            trace.provider = llm_resp.provider
            trace.model = llm_resp.model
            tokens_used = llm_resp.tokens_used
            trace.add_step(TurnPhase.LLM_REASONING, f"Provider={llm_resp.provider} model={llm_resp.model}")

            # 4b. Verify structured tool calls & strip stray tokens before PermissionEngine
            v_res = self.verifier.verify(
                raw_text=llm_resp.text,
                tool_calls=llm_resp.tool_calls,
                tool_registry=self.tools,
                knowledge_hits=knowledge_hits,
            )
            reply_text = v_res.cleaned_text
            verified_tool_calls = v_res.valid_tool_calls
            if v_res.dropped_tool_calls or v_res.grounded_citations or llm_resp.provider == "maya_native":
                trace.add_step(
                    TurnPhase.RESPONSE_VERIFIED,
                    f"valid_tools={len(verified_tool_calls)}, dropped={len(v_res.dropped_tool_calls)}, grounded={len(v_res.grounded_citations)}",
                )

            # 5. Evaluate any verified tool calls strictly through PermissionEngine
            if verified_tool_calls:
                trace.add_step(TurnPhase.TOOL_EVALUATION, f"Evaluating {len(verified_tool_calls)} tool calls")
                tool_outputs: List[str] = []
                tool_ctx = {
                    "memory_store": self.memory,
                    "knowledge_store": self.knowledge,
                    "db_session": session,
                    "owner_id": principal.owner_id,
                }
                for tc in verified_tool_calls:
                    exec_res = await self.tools.execute(
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        principal=principal,
                        context=tool_ctx,
                        initiated_by_llm=True,
                        owner_approved=False,
                    )
                    trace.tool_events.append({
                        "tool": tc.name,
                        "executed": exec_res.executed,
                        "risk_level": int(exec_res.decision.risk_level),
                        "approval_required": exec_res.approval_required,
                        "reason": exec_res.decision.reason,
                    })
                    if exec_res.executed:
                        tool_outputs.append(f"{tc.name}: {exec_res.output}")
                    elif exec_res.approval_required:
                        approval = ApprovalRequest(
                            owner_id=principal.owner_id,
                            action_name=tc.name,
                            risk_level=int(exec_res.decision.risk_level),
                            target_resource=str(tc.arguments.get("target_resource") or "") or None,
                            summary=f"LLM requested '{tc.name}'",
                            parameters_json=tc.arguments,
                            status="pending",
                            strong_confirmation_required=exec_res.decision.requires_strong_confirmation,
                        )
                        session.add(approval)
                        session.flush()
                        pending_approvals.append({
                            "id": approval.id,
                            "action_name": approval.action_name,
                            "risk_level": approval.risk_level,
                            "summary": approval.summary,
                        })
                        tool_outputs.append(f"Action '{tc.name}' requires owner approval (request {approval.id}).")
                    else:
                        tool_outputs.append(f"Action '{tc.name}' blocked: {exec_res.error}")

                if tool_outputs and not reply_text:
                    # Synthesize final reply with tool results
                    follow_msgs = list(messages) + [
                        LLMMessage(role="tool", content="\n".join(tool_outputs), name="tool_results")
                    ]
                    follow_resp = await self.llm.generate(follow_msgs, preferred_provider=preferred_provider, max_tokens=max_tokens)
                    reply_text = follow_resp.text or "\n".join(tool_outputs)

            # 6. Extract memory candidates (never auto-approved unless explicit)
            for cand in self.mem0.extract_candidates(principal.owner_id, user_text, reply_text):
                self.memory.add_memory(
                    session=session,
                    owner_id=principal.owner_id,
                    content=cand.content,
                    category=cand.category,
                    provenance=cand.provenance,
                    confidence=cand.confidence,
                    privacy_level="private",
                    user_approved=False,
                    source_conversation_id=conv.id,
                )

        if not reply_text:
            reply_text = "I processed your request."

        spoken_text = clean_spoken_text(reply_text) or reply_text
        final_text = spoken_text if voice_mode else reply_text

        trace.add_step(TurnPhase.COMPLETED, "Turn completed")
        assistant_msg = self.conversations.append_message(
            session=session,
            conversation=conv,
            role="assistant",
            content=final_text,
            language=norm_lang,
            provider=trace.provider,
            model=trace.model,
            tokens_used=tokens_used,
            trace_id=trace.trace_id,
            metadata={"route": trace.route, "pending_approvals": pending_approvals},
        )

        self.audit.record(
            AuditEvent(
                event_type="assistant_turn",
                actor=principal.username,
                action="process_turn",
                outcome="success",
                risk_level=0,
                resource=conv.id,
                device_id=principal.device_id,
                details={"route": trace.route, "provider": trace.provider, "trace_id": trace.trace_id},
            )
        )

        return OrchestratorResponse(
            conversation_id=conv.id,
            user_message_id=user_msg.id,
            assistant_message_id=assistant_msg.id,
            response_text=final_text,
            spoken_text=spoken_text,
            language=norm_lang,
            route=trace.route,
            provider=trace.provider or "unknown",
            model=trace.model or "unknown",
            tokens_used=tokens_used,
            trace=trace.to_dict(),
            pending_approvals=pending_approvals,
            should_stop_audio=should_stop_audio,
            should_clear_history=should_clear_history,
        )
