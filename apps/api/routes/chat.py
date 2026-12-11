"""Conversation Management, Chat Turn, and Streaming SSE Routes."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from apps.api.deps import AppContainer, get_container, get_current_principal, get_db_session
from apps.api.schemas import ChatTurnRequest, ConversationCreateRequest
from providers.llm.base import LLMMessage
from security.authorization.policy import Principal


router = APIRouter(tags=["conversations", "chat"])


@router.get("/conversations")
def list_conversations(
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    rows = container.conversations.list_conversations(session, principal.owner_id)
    return {
        "conversations": [
            {
                "id": c.id,
                "title": c.title,
                "language": c.language,
                "summary": c.summary,
                "updated_at": c.updated_at.isoformat(),
                "created_at": c.created_at.isoformat(),
            }
            for c in rows
        ]
    }


@router.post("/conversations")
def create_conversation(
    req: ConversationCreateRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    conv = container.conversations.create_conversation(
        session=session,
        owner_id=principal.owner_id,
        title=req.title,
        language=req.language,
    )
    return {
        "id": conv.id,
        "title": conv.title,
        "language": conv.language,
        "created_at": conv.created_at.isoformat(),
    }


@router.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: str,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    conv = container.conversations.get_conversation(session, principal.owner_id, conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    msgs = container.conversations.get_messages(session, principal.owner_id, conversation_id)
    return {
        "conversation": {"id": conv.id, "title": conv.title, "summary": conv.summary, "language": conv.language},
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "language": m.language,
                "provider": m.provider,
                "model": m.model,
                "tokens_used": m.tokens_used,
                "trace_id": m.trace_id,
                "created_at": m.created_at.isoformat(),
            }
            for m in msgs
        ],
    }


@router.post("/conversations/{conversation_id}/summarize")
def summarize_conversation(
    conversation_id: str,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    summary = container.conversations.summarize_locally(session, principal.owner_id, conversation_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Conversation not found or empty.")
    return {"conversation_id": conversation_id, "summary": summary}


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    deleted = container.conversations.delete_conversation(session, principal.owner_id, conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": conversation_id}


@router.post("/chat/turn")
async def chat_turn(
    req: ChatTurnRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    res = await container.orchestrator.process_turn(
        session=session,
        principal=principal,
        user_text=req.message,
        conversation_id=req.conversation_id,
        language=req.language,
        voice_mode=req.voice_mode,
        preferred_provider=req.preferred_provider,
    )
    return {
        "conversation_id": res.conversation_id,
        "user_message_id": res.user_message_id,
        "assistant_message_id": res.assistant_message_id,
        "response_text": res.response_text,
        "spoken_text": res.spoken_text,
        "language": res.language,
        "route": res.route,
        "provider": res.provider,
        "model": res.model,
        "tokens_used": res.tokens_used,
        "pending_approvals": res.pending_approvals,
        "should_stop_audio": res.should_stop_audio,
        "trace": res.trace,
    }


@router.post("/chat/stream")
async def chat_stream(
    req: ChatTurnRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    """Server-Sent Events streaming endpoint for progressive assistant output."""
    norm_lang = container.lang_router.normalize_language_code(req.language)
    conv = None
    if req.conversation_id:
        conv = container.conversations.get_conversation(session, principal.owner_id, req.conversation_id)
    if conv is None:
        conv = container.conversations.create_conversation(session, principal.owner_id, language=norm_lang)

    container.conversations.append_message(
        session=session,
        conversation=conv,
        role="user",
        content=req.message.strip(),
        language=norm_lang,
    )
    history = container.conversations.get_history_as_llm_messages(session, conv.id, limit=20)
    if history and history[-1].role == "user":
        history = history[:-1]
    messages = container.orchestrator.assembler.build_messages(
        user_text=req.message.strip(),
        history=history,
        language=norm_lang,
        voice_mode=req.voice_mode,
    )
    conv_id = conv.id
    session.commit()

    async def _event_stream():
        collected: list[str] = []
        fast = container.orchestrator.fast_path.try_handle(req.message, language=norm_lang)
        if fast is not None:
            collected.append(fast.response_text)
            yield f"data: {json.dumps({'delta': fast.response_text, 'done': False})}\n\n"
            yield f"data: {json.dumps({'delta': '', 'done': True, 'conversation_id': conv_id, 'route': f'fast_path:{fast.command_type}'})}\n\n"
        else:
            async for chunk in container.llm_router.stream(
                messages=messages,
                preferred_provider=req.preferred_provider,
            ):
                if chunk.delta:
                    collected.append(chunk.delta)
                payload = {
                    "delta": chunk.delta,
                    "done": chunk.done,
                    "conversation_id": conv_id,
                    "finish_reason": chunk.finish_reason,
                }
                yield f"data: {json.dumps(payload)}\n\n"

        full_text = "".join(collected).strip()
        if full_text:
            with container.db.session_scope() as write_sess:
                c = container.conversations.get_conversation(write_sess, principal.owner_id, conv_id)
                if c is not None:
                    container.conversations.append_message(
                        session=write_sess,
                        conversation=c,
                        role="assistant",
                        content=full_text,
                        language=norm_lang,
                    )

    return StreamingResponse(_event_stream(), media_type="text/event-stream")
