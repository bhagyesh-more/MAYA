"""MAYA Streaming Voice Pipeline Coordinator (Pipecat- & Legacy-Orchestrator Inspired).

Manages:
- WebSocket voice sessions with reconnection & generation/turn tokens
- Energy-based VAD endpointing on streamed PCM frames
- Turn management & barge-in interruption (stale turn cancellation)
- Streaming STT + Orchestrator + Streaming TTS + Text fallback
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import struct
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy.orm import Session

from core.reasoning.orchestrator import MayaOrchestrator
from providers.stt.adapters import STTRouter
from providers.tts.adapters import TTSRouter
from security.authorization.policy import Principal
from src.core.conversation import clean_spoken_text


class VoiceTurnState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"


def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    """Computes normalized RMS [0.0..1.0] on 16-bit little-endian mono PCM audio."""
    if len(pcm_bytes) < 2:
        return 0.0
    sample_count = len(pcm_bytes) // 2
    samples = struct.unpack(f"<{sample_count}h", pcm_bytes[: sample_count * 2])
    mean_sq = sum((s / 32768.0) ** 2 for s in samples) / max(1, sample_count)
    return math.sqrt(mean_sq)


@dataclass
class VoiceSession:
    """State for one connected voice client (PWA or device companion)."""
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    conversation_id: Optional[str] = None
    language: str = "en"
    state: VoiceTurnState = VoiceTurnState.IDLE
    turn_generation: int = 0
    audio_buffer: bytearray = field(default_factory=bytearray)
    vad_threshold: float = 0.015

    def start_new_turn(self) -> int:
        self.turn_generation += 1
        self.audio_buffer.clear()
        self.state = VoiceTurnState.LISTENING
        return self.turn_generation

    def interrupt_barge_in(self) -> int:
        """Cancels in-flight response generation/TTS cleanly via generation increment."""
        self.turn_generation += 1
        self.audio_buffer.clear()
        self.state = VoiceTurnState.INTERRUPTED
        return self.turn_generation

    def ingest_pcm_chunk(self, pcm_bytes: bytes) -> Dict[str, Any]:
        self.audio_buffer.extend(pcm_bytes)
        rms = compute_pcm16_rms(pcm_bytes)
        is_speech = rms >= self.vad_threshold
        return {
            "rms": round(rms, 5),
            "speech_detected": is_speech,
            "buffered_bytes": len(self.audio_buffer),
        }


class VoicePipelineService:
    """Coordinates STT -> MayaOrchestrator -> TTS with barge-in and text fallback."""

    def __init__(
        self,
        orchestrator: MayaOrchestrator,
        stt_router: STTRouter,
        tts_router: TTSRouter,
    ):
        self.orchestrator = orchestrator
        self.stt = stt_router
        self.tts = tts_router
        self._sessions: Dict[str, VoiceSession] = {}

    def get_or_create_session(self, session_id: Optional[str] = None, language: str = "en") -> VoiceSession:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        sess = VoiceSession(session_id=session_id or uuid.uuid4().hex[:16], language=language)
        self._sessions[sess.session_id] = sess
        return sess

    async def process_voice_turn(
        self,
        db_session: Session,
        principal: Principal,
        voice_session: VoiceSession,
        audio_bytes: Optional[bytes] = None,
        mime_type: str = "audio/wav",
        text_fallback: Optional[str] = None,
        conversation_id: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes a complete voice turn (or seamless text fallback) with generation guard."""
        turn_gen = voice_session.turn_generation
        target_lang = language or voice_session.language
        conv_id = conversation_id or voice_session.conversation_id

        transcript = (text_fallback or "").strip()
        stt_provider = "text_fallback"

        if not transcript:
            payload_bytes = audio_bytes if audio_bytes is not None else bytes(voice_session.audio_buffer)
            voice_session.state = VoiceTurnState.TRANSCRIBING
            stt_res = await self.stt.transcribe(payload_bytes, mime_type=mime_type, language=target_lang)
            if voice_session.turn_generation != turn_gen:
                return {"interrupted": True, "turn_generation": turn_gen}
            if not stt_res.success or not stt_res.text:
                voice_session.state = VoiceTurnState.IDLE
                return {
                    "success": False,
                    "interrupted": False,
                    "error": stt_res.error_message or "Empty transcription",
                    "stt_provider": stt_res.provider,
                    "text_fallback_available": True,
                }
            transcript = stt_res.text
            stt_provider = stt_res.provider
            target_lang = stt_res.language or target_lang

        voice_session.state = VoiceTurnState.THINKING
        orch_res = await self.orchestrator.process_turn(
            session=db_session,
            principal=principal,
            user_text=transcript,
            conversation_id=conv_id,
            language=target_lang,
            voice_mode=True,
        )
        voice_session.conversation_id = orch_res.conversation_id

        if voice_session.turn_generation != turn_gen:
            return {"interrupted": True, "turn_generation": turn_gen}

        voice_session.state = VoiceTurnState.SPEAKING
        spoken = clean_spoken_text(orch_res.spoken_text) or orch_res.response_text
        tts_res = await self.tts.synthesize(spoken, language=orch_res.language)
        voice_session.state = VoiceTurnState.IDLE

        return {
            "success": True,
            "interrupted": False,
            "session_id": voice_session.session_id,
            "conversation_id": orch_res.conversation_id,
            "transcript": transcript,
            "stt_provider": stt_provider,
            "response_text": orch_res.response_text,
            "spoken_text": spoken,
            "language": orch_res.language,
            "llm_provider": orch_res.provider,
            "tts_provider": tts_res.provider,
            "tts_voice": tts_res.voice_id,
            "use_browser_speech": tts_res.use_browser_speech,
            "audio_bytes_len": len(tts_res.audio_bytes),
            "audio_bytes": tts_res.audio_bytes,
            "mime_type": tts_res.mime_type,
            "should_stop_audio": orch_res.should_stop_audio,
            "pending_approvals": orch_res.pending_approvals,
            "trace": orch_res.trace,
        }
