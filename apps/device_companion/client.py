"""MAYA Device Companion Secure Cloud Client & Offline Fast-Path Fallback.

Connects securely to MAYA Cloud over HTTPS/WSS using an enrolled revocable device token.
Never exposes a public shell or remote unrestricted command execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

from src.core.commands import CommandHandler
from src.language.router import LanguageRouter


ALLOWED_LOCAL_CAPABILITIES = ("system_info_read", "local_tts_playback", "edge_wake_word")


@dataclass
class CompanionConfig:
    cloud_base_url: str = "http://localhost:8000"
    device_token: str = ""
    language: str = "en"
    request_timeout_sec: float = 12.0


class DeviceCompanionClient:
    """Secure edge companion bridging approved local capabilities to MAYA Cloud."""

    def __init__(
        self,
        config: CompanionConfig,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.config = config
        self._transport = transport
        self._offline_commands = CommandHandler(LanguageRouter(default_language=config.language))

    def _headers(self) -> Dict[str, str]:
        return {
            "X-Device-Token": self.config.device_token,
            "Content-Type": "application/json",
        }

    def list_safe_local_capabilities(self) -> List[str]:
        return list(ALLOWED_LOCAL_CAPABILITIES)

    async def send_text_query(
        self,
        text: str,
        conversation_id: Optional[str] = None,
        voice_mode: bool = False,
    ) -> Dict[str, Any]:
        """Sends text to MAYA Cloud; falls back to safe local fast-path if offline."""
        url = f"{self.config.cloud_base_url.rstrip('/')}/api/v1/chat/turn"
        payload = {
            "message": text,
            "conversation_id": conversation_id,
            "language": self.config.language,
            "voice_mode": voice_mode,
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.config.request_timeout_sec,
                transport=self._transport,
            ) as client:
                resp = await client.post(url, headers=self._headers(), json=payload)
            if resp.status_code == 200:
                data = resp.json()
                data["mode"] = "cloud"
                return data
            return {
                "mode": "cloud_error",
                "status_code": resp.status_code,
                "error": resp.text[:200],
            }
        except Exception as exc:
            # Offline fallback strictly limited to deterministic safe local fast-path commands
            local_res = self._offline_commands.handle_command(text, detected_language=self.config.language)
            if local_res.command_type != "UNKNOWN":
                return {
                    "mode": "offline_local_fast_path",
                    "command_type": local_res.command_type,
                    "response_text": local_res.response_text,
                    "language": local_res.language,
                }
            return {
                "mode": "offline",
                "response_text": (
                    "MAYA Cloud is currently unreachable, and this query requires cloud intelligence."
                ),
                "error": str(exc),
            }
