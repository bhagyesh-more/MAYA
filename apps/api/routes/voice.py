"""Voice Interaction Routes (REST Audio Upload, Text Fallback, and WebSocket Streaming)."""

from __future__ import annotations

import base64
import json
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session
from starlette.websockets import WebSocketDisconnected, WebSocketState

from apps.api.deps import (
    AppContainer,
    authenticate_bearer_or_device,
    get_container,
    get_current_principal,
    get_db_session,
)
from apps.api.schemas import VoiceTextTurnRequest
from security.authorization.policy import Principal


router = APIRouter(tags=["voice"])


@router.get("/voice/status")
def voice_status(
    _principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
):
    return {
        "stt_providers": container.stt_router.available_providers(),
        "tts_providers": container.tts_router.list_available(),
        "supported_languages": ["en", "hi", "mr"],
        "browser_fallback_supported": True,
    }


@router.post("/voice/turn")
async def voice_audio_turn(
    audio: Optional[UploadFile] = File(default=None),
    text_fallback: Optional[str] = Form(default=None),
    conversation_id: Optional[str] = Form(default=None),
    language: str = Form(default="en"),
    session_id: Optional[str] = Form(default=None),
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    audio_bytes = await audio.read() if audio is not None else b""
    mime = audio.content_type if (audio is not None and audio.content_type) else "audio/wav"
    v_sess = container.voice_pipeline.get_or_create_session(session_id=session_id, language=language)
    v_sess.start_new_turn()

    res = await container.voice_pipeline.process_voice_turn(
        db_session=session,
        principal=principal,
        voice_session=v_sess,
        audio_bytes=audio_bytes,
        mime_type=mime,
        text_fallback=text_fallback,
        conversation_id=conversation_id,
        language=language,
    )
    out = dict(res)
    raw_audio = out.pop("audio_bytes", b"")
    out["audio_base64"] = base64.b64encode(raw_audio).decode("ascii") if raw_audio else None
    return out


@router.post("/voice/text-turn")
async def voice_text_turn(
    req: VoiceTextTurnRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    """Text-to-speech voice turn (used by browser Web Speech STT or text fallback)."""
    v_sess = container.voice_pipeline.get_or_create_session(session_id=req.session_id, language=req.language)
    v_sess.start_new_turn()
    res = await container.voice_pipeline.process_voice_turn(
        db_session=session,
        principal=principal,
        voice_session=v_sess,
        text_fallback=req.text,
        conversation_id=req.conversation_id,
        language=req.language,
    )
    out = dict(res)
    raw_audio = out.pop("audio_bytes", b"")
    out["audio_base64"] = base64.b64encode(raw_audio).decode("ascii") if raw_audio else None
    return out


@router.websocket("/voice/ws")
async def voice_websocket(
    websocket: WebSocket,
    token: Optional[str] = Query(default=None),
    device_token: Optional[str] = Query(default=None),
    session_id: Optional[str] = Query(default=None),
    language: str = Query(default="en"),
):
    """Bi-directional WebSocket supporting PCM audio frames, VAD feedback, barge-in, and text fallback."""
    container: AppContainer = websocket.app.state.container
    bearer = token or (websocket.headers.get("authorization") or "").replace("Bearer ", "").strip() or None
    dev_tok = device_token or websocket.headers.get("x-device-token")

    try:
        with container.db.session_scope() as session:
            principal = authenticate_bearer_or_device(container, session, bearer, dev_tok)
    except HTTPException:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    v_sess = container.voice_pipeline.get_or_create_session(session_id=session_id, language=language)
    await websocket.send_json({
        "type": "session_ready",
        "session_id": v_sess.session_id,
        "state": v_sess.state.value,
        "language": v_sess.language,
    })

    try:
        while True:
            if websocket.client_state == WebSocketState.DISCONNECTED:
                break
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"] is not None:
                vad_info = v_sess.ingest_pcm_chunk(msg["bytes"])
                await websocket.send_json({"type": "vad_status", **vad_info})
            elif "text" in msg and msg["text"] is not None:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    data = {"type": "text_turn", "text": msg["text"]}

                mtype = data.get("type", "")
                if mtype == "ping":
                    await websocket.send_json({"type": "pong", "session_id": v_sess.session_id})
                elif mtype == "start_turn":
                    gen = v_sess.start_new_turn()
                    await websocket.send_json({"type": "turn_started", "turn_generation": gen})
                elif mtype == "barge_in":
                    gen = v_sess.interrupt_barge_in()
                    await websocket.send_json({"type": "interrupted", "turn_generation": gen})
                elif mtype in ("end_audio", "text_turn"):
                    with container.db.session_scope() as db_sess:
                        res = await container.voice_pipeline.process_voice_turn(
                            db_session=db_sess,
                            principal=principal,
                            voice_session=v_sess,
                            text_fallback=data.get("text"),
                            conversation_id=data.get("conversation_id"),
                            language=data.get("language") or v_sess.language,
                        )
                    if websocket.application_state != WebSocketState.CONNECTED:
                        break
                    out = dict(res)
                    raw_audio = out.pop("audio_bytes", b"")
                    out["audio_base64"] = base64.b64encode(raw_audio).decode("ascii") if raw_audio else None
                    out["type"] = "voice_response"
                    await websocket.send_json(out)
    except (WebSocketDisconnect, WebSocketDisconnected):
        return
