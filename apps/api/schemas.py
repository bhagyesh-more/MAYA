"""Pydantic API Contracts for MAYA v1."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)
    device_name: Optional[str] = Field(default=None, max_length=120)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_seconds: int


class RefreshRequest(BaseModel):
    refresh_token: str


class DeviceEnrollRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    device_type: str = Field(default="windows_companion", pattern="^(browser_pwa|windows_companion|mobile|satellite)$")
    capabilities: List[str] = Field(default_factory=lambda: ["voice_edge", "local_notifications"])


class DeviceEnrollResponse(BaseModel):
    device_id: str
    name: str
    device_type: str
    device_token: str
    capabilities: List[str]


class ChatTurnRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    conversation_id: Optional[str] = None
    language: str = Field(default="en")
    voice_mode: bool = False
    preferred_provider: Optional[str] = None


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Conversation", max_length=200)
    language: str = Field(default="en")


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    category: str = Field(default="fact")
    privacy_level: str = Field(default="private")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    user_approved: bool = True
    retention_days: Optional[int] = Field(default=None, ge=1, le=3650)


class MemoryUpdateRequest(BaseModel):
    content: Optional[str] = Field(default=None, min_length=1, max_length=4000)
    category: Optional[str] = None
    privacy_level: Optional[str] = None
    user_approved: Optional[bool] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class TaskCreateRequest(BaseModel):
    job_type: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    payload: Dict[str, Any] = Field(default_factory=dict)
    risk_level: int = Field(default=0, ge=0, le=4)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    delay_seconds: int = Field(default=0, ge=0, le=86400)
    target_resource: Optional[str] = None


class ApprovalDecisionRequest(BaseModel):
    approved: bool
    strong_confirmation_phrase: Optional[str] = None
    note: Optional[str] = None


class ToolExecuteRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    owner_approved: bool = False
    strong_confirmation_verified: bool = False


class EvolutionProposeRequest(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    gap_description: str = Field(min_length=5, max_length=4000)
    target_files: List[str] = Field(default_factory=list)


class VoiceTextTurnRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    conversation_id: Optional[str] = None
    language: str = Field(default="en")
    session_id: Optional[str] = None
