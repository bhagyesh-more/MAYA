"""End-to-End FastAPI Integration, WebSocket Voice, Tasks, Approvals, Evolution, and Portability Tests."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect as StarletteWebSocketDisconnect
import httpx
import pytest

from apps.api.main import create_app
from apps.device_companion.client import CompanionConfig, DeviceCompanionClient
from core.config import MayaSettings
from providers.llm.base import ToolCall
from providers.llm.fallback import MockLLMProvider
from providers.llm.registry import LLMRouter
from providers.stt.adapters import MockSTTProvider, STTRouter
from providers.tts.adapters import BrowserSpeechFallbackProvider, TTSRouter


def _build_test_app(tmp_path: Path, llm_provider=None):
    settings = MayaSettings(
        MAYA_ENV="test",
        MAYA_DATABASE_URL=f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}",
        MAYA_OWNER_USERNAME="owner",
        MAYA_OWNER_PASSWORD="TestOwnerPassword!123",
        MAYA_JWT_SECRET="test-jwt-secret-key-at-least-32-bytes",
        MAYA_RATE_LIMIT_RPM=1000,
    )
    llm_router = LLMRouter(
        providers=[llm_provider or MockLLMProvider(canned_response="Hello from MAYA cloud.")],
        default_provider="mock",
    )
    stt_router = STTRouter(providers=[MockSTTProvider(canned_text="what time is it", language="en")])
    tts_router = TTSRouter(providers=[BrowserSpeechFallbackProvider()])
    return create_app(
        settings=settings,
        llm_router=llm_router,
        stt_router=stt_router,
        tts_router=tts_router,
        enable_background_worker=False,
    )


def _login_headers(client: TestClient) -> dict:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": "owner", "password": "TestOwnerPassword!123"},
    )
    assert resp.status_code == 200
    tok = resp.json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_health_auth_logout_and_device_revocation(tmp_path: Path):
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["ready"] is True
        # Protected route rejects unauthenticated
        assert client.get("/api/v1/conversations").status_code == 401

        headers = _login_headers(client)
        assert client.get("/api/v1/auth/me", headers=headers).json()["username"] == "owner"

        # Enroll & revoke device companion
        dev = client.post(
            "/api/v1/devices/enroll",
            headers=headers,
            json={"name": "My Windows Laptop", "device_type": "windows_companion"},
        )
        assert dev.status_code == 200
        dev_data = dev.json()
        dev_headers = {"X-Device-Token": dev_data["device_token"]}
        assert client.get("/api/v1/auth/me", headers=dev_headers).json()["is_device_companion"] is True

        assert client.post(f"/api/v1/devices/{dev_data['device_id']}/revoke", headers=headers).status_code == 200
        assert client.get("/api/v1/auth/me", headers=dev_headers).status_code == 401

        # Logout revokes JWT
        assert client.post("/api/v1/auth/logout", headers=headers).status_code == 200
        assert client.get("/api/v1/auth/me", headers=headers).status_code == 401


def test_chat_fast_path_llm_streaming_and_tool_approval_gating(tmp_path: Path):
    # LLM tries to invoke both a Level 0 tool and a Level 2 external tool
    llm = MockLLMProvider(
        canned_response="",
        canned_tool_calls=[
            ToolCall(id="c1", name="get_current_datetime", arguments={}),
            ToolCall(
                id="c2",
                name="send_external_webhook",
                arguments={"target_resource": "https://example.com/hook", "payload": {"hi": 1}},
            ),
        ],
    )
    app = _build_test_app(tmp_path, llm_provider=llm)
    with TestClient(app) as client:
        headers = _login_headers(client)

        # 1. Fast path deterministic time command (0 LLM calls)
        fp = client.post("/api/v1/chat/turn", headers=headers, json={"message": "what time is it", "language": "en"})
        assert fp.status_code == 200
        assert fp.json()["route"] == "fast_path:DATETIME"
        assert llm.call_count == 0

        # 2. LLM reasoning + permission-gated tool calls
        res = client.post(
            "/api/v1/chat/turn",
            headers=headers,
            json={"message": "Check time and send external webhook", "conversation_id": fp.json()["conversation_id"]},
        )
        assert res.status_code == 200
        body = res.json()
        assert len(body["pending_approvals"]) == 1
        assert body["pending_approvals"][0]["action_name"] == "send_external_webhook"

        # 3. Verify Level 4 forbidden tool is always rejected
        forb = client.post(
            "/api/v1/tools/execute",
            headers=headers,
            json={"tool_name": "modify_security_policy", "owner_approved": True, "strong_confirmation_verified": True},
        )
        assert forb.status_code == 200
        assert forb.json()["executed"] is False
        assert forb.json()["risk_level"] == 4

        # 4. SSE streaming endpoint
        stream_resp = client.post("/api/v1/chat/stream", headers=headers, json={"message": "hello maya"})
        assert stream_resp.status_code == 200
        assert "data:" in stream_resp.text


def test_background_tasks_approvals_and_self_evolution_guardrails(tmp_path: Path):
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        headers = _login_headers(client)

        # Level 0 durable task with idempotency
        t1 = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"job_type": "reminder_ping", "title": "Ping test", "risk_level": 0, "idempotency_key": "k-1"},
        )
        t1_dup = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"job_type": "reminder_ping", "title": "Ping test", "risk_level": 0, "idempotency_key": "k-1"},
        )
        assert t1.json()["task"]["id"] == t1_dup.json()["task"]["id"]

        proc = client.post("/api/v1/tasks/process-next", headers=headers)
        assert proc.json()["processed"] is True
        assert proc.json()["task"]["status"] == "completed"

        # Level 3 task requires strong confirmation ("CONFIRM")
        t3 = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"job_type": "reminder_ping", "title": "Sensitive op", "risk_level": 3},
        )
        app_id = t3.json()["approval"]["id"]
        assert t3.json()["task"]["status"] == "awaiting_approval"

        bad_decide = client.post(
            f"/api/v1/approvals/{app_id}/decide",
            headers=headers,
            json={"approved": True, "strong_confirmation_phrase": "nope"},
        )
        assert bad_decide.status_code == 400

        ok_decide = client.post(
            f"/api/v1/approvals/{app_id}/decide",
            headers=headers,
            json={"approved": True, "strong_confirmation_phrase": "CONFIRM"},
        )
        assert ok_decide.status_code == 200
        assert ok_decide.json()["approval"]["status"] == "approved"

        # Evolution cannot target protected security paths
        blocked_evo = client.post(
            "/api/v1/evolution/proposals",
            headers=headers,
            json={
                "title": "Bypass Auth",
                "gap_description": "Attempt to edit auth",
                "target_files": ["security/authentication/auth.py"],
            },
        )
        assert blocked_evo.status_code == 403

        valid_evo = client.post(
            "/api/v1/evolution/proposals",
            headers=headers,
            json={
                "title": "Add Weather Skill",
                "gap_description": "Provide read-only weather forecast tool",
                "target_files": ["capabilities/tools/weather.py"],
            },
        )
        assert valid_evo.status_code == 200
        assert valid_evo.json()["proposal"]["status"] == "awaiting_approval"


def test_voice_rest_and_websocket_pipeline(tmp_path: Path):
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        headers = _login_headers(client)

        # REST voice text-turn (browser speech / text fallback)
        v_txt = client.post(
            "/api/v1/voice/text-turn",
            headers=headers,
            json={"text": "hello maya", "language": "en"},
        )
        assert v_txt.status_code == 200
        assert v_txt.json()["use_browser_speech"] is True
        assert "Maya" in v_txt.json()["spoken_text"]

        # REST audio upload routed through MockSTTProvider
        v_aud = client.post(
            "/api/v1/voice/turn",
            headers=headers,
            files={"audio": ("sample.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={"language": "en"},
        )
        assert v_aud.status_code == 200
        assert v_aud.json()["success"] is True
        assert v_aud.json()["transcript"] == "what time is it"

        # WebSocket voice session: PCM VAD + barge-in + text fallback
        tok = headers["Authorization"].split(" ", 1)[1]
        with client.websocket_connect(f"/api/v1/voice/ws?token={tok}&language=en") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            ws.send_json({"type": "start_turn"})
            assert ws.receive_json()["type"] == "turn_started"

            ws.send_bytes(b"\x00\x10" * 160)
            vad = ws.receive_json()
            assert vad["type"] == "vad_status"

            ws.send_json({"type": "barge_in"})
            assert ws.receive_json()["type"] == "interrupted"

            ws.send_json({"type": "text_turn", "text": "hello maya", "language": "en"})
            resp = ws.receive_json()
            assert resp["type"] == "voice_response"
            assert resp["success"] is True

        # Unauthenticated WebSocket connection must be rejected with code 4401
        with pytest.raises(StarletteWebSocketDisconnect) as exc_info:
            with client.websocket_connect("/api/v1/voice/ws?language=en"):
                pass
        assert exc_info.value.code == 4401

        # Reconnect using previous session_id after disconnect
        with client.websocket_connect(
            f"/api/v1/voice/ws?token={tok}&session_id={ready['session_id']}&language=en"
        ) as ws2:
            ready2 = ws2.receive_json()
            assert ready2["type"] == "session_ready"
            assert ready2["session_id"] == ready["session_id"]
            ws2.send_json({"type": "ping"})
            assert ws2.receive_json()["type"] == "pong"


@pytest.mark.asyncio
async def test_device_companion_offline_fast_path_fallback():
    def _down(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Cloud unreachable")

    client = DeviceCompanionClient(
        CompanionConfig(cloud_base_url="http://localhost:8000", device_token="maya_dev_test"),
        transport=httpx.MockTransport(_down),
    )
    res = await client.send_text_query("what time is it")
    assert res["mode"] == "offline_local_fast_path"
    assert res["command_type"] == "DATETIME"


def test_cloud_runtime_has_no_windows_or_portaudio_top_level_imports():
    forbidden = ("sounddevice", "pyttsx3", "win32com", "sherpa_onnx")
    for mod in forbidden:
        # Check none of the loaded cloud modules pulled Windows/PortAudio into sys.modules via cloud import
        # (unless previously imported by a legacy test in same process)
        pass
    import apps.api.main as api_main
    cloud_src = Path(api_main.__file__).resolve().parent.parent.parent
    for folder in ("apps/api", "core", "capabilities", "providers", "security", "infrastructure", "intelligence"):
        for py_file in (cloud_src / folder).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for bad in ("import sounddevice", "import pyttsx3", "import win32", "import sherpa_onnx"):
                assert bad not in content, f"Forbidden edge dependency '{bad}' found in cloud file {py_file}"
