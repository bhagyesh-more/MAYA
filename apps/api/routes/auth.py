"""Authentication, Session Management, and Device Enrollment Routes."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.deps import AppContainer, bearer_scheme, get_container, get_current_principal, get_db_session
from apps.api.schemas import DeviceEnrollRequest, DeviceEnrollResponse, LoginRequest, RefreshRequest, TokenResponse
from infrastructure.database.models import EnrolledDevice, OwnerAccount, RevokedToken
from security.audit.logger import AuditEvent
from security.authentication.auth import generate_device_token, verify_password
from security.authorization.policy import Principal


router = APIRouter(tags=["auth", "devices"])


@router.post("/auth/login", response_model=TokenResponse)
def login(
    req: LoginRequest,
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    owner = session.scalar(select(OwnerAccount).where(OwnerAccount.username == req.username))
    if owner is None or not verify_password(req.password, owner.password_hash):
        container.audit.record(
            AuditEvent(
                event_type="auth_login_failed",
                actor=req.username,
                action="login",
                outcome="denied",
                risk_level=1,
            )
        )
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials.")

    access_tok, _, _ = container.auth.create_access_token(subject=owner.id)
    refresh_tok, _, _ = container.auth.create_refresh_token(subject=owner.id)
    container.audit.record(
        AuditEvent(
            event_type="auth_login_success",
            actor=owner.username,
            action="login",
            outcome="success",
            risk_level=0,
        )
    )
    return TokenResponse(
        access_token=access_tok,
        refresh_token=refresh_tok,
        expires_in_seconds=container.settings.access_token_ttl_minutes * 60,
    )


@router.post("/auth/refresh", response_model=TokenResponse)
def refresh_session(
    req: RefreshRequest,
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    try:
        payload = container.auth.verify_token(req.refresh_token, expected_type="refresh")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

    if session.get(RevokedToken, payload.jti) is not None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token has been revoked.")

    access_tok, _, _ = container.auth.create_access_token(subject=payload.sub, device_id=payload.device_id)
    refresh_tok, _, _ = container.auth.create_refresh_token(subject=payload.sub, device_id=payload.device_id)
    return TokenResponse(
        access_token=access_tok,
        refresh_token=refresh_tok,
        expires_in_seconds=container.settings.access_token_ttl_minutes * 60,
    )


@router.post("/auth/logout")
def logout(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    if credentials and principal.session_jti:
        payload = container.auth.verify_token(credentials.credentials, expected_type="access")
        if session.get(RevokedToken, payload.jti) is None:
            session.add(RevokedToken(jti=payload.jti, expires_at=payload.exp))
    container.audit.record(
        AuditEvent(
            event_type="auth_logout",
            actor=principal.username,
            action="logout",
            outcome="success",
        )
    )
    return {"logged_out": True}


@router.get("/auth/me")
def me(principal: Principal = Depends(get_current_principal)):
    return {
        "owner_id": principal.owner_id,
        "username": principal.username,
        "role": principal.role,
        "device_id": principal.device_id,
        "is_device_companion": principal.is_device_companion,
    }


@router.post("/devices/enroll", response_model=DeviceEnrollResponse)
def enroll_device(
    req: DeviceEnrollRequest,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    raw_token, token_hash = generate_device_token()
    dev = EnrolledDevice(
        owner_id=principal.owner_id,
        name=req.name.strip(),
        device_type=req.device_type,
        token_hash=token_hash,
        capabilities_json=req.capabilities,
        is_revoked=False,
    )
    session.add(dev)
    session.flush()
    container.audit.record(
        AuditEvent(
            event_type="device_enrolled",
            actor=principal.username,
            action="enroll_device",
            outcome="success",
            risk_level=1,
            resource=dev.id,
            details={"name": dev.name, "device_type": dev.device_type},
        )
    )
    return DeviceEnrollResponse(
        device_id=dev.id,
        name=dev.name,
        device_type=dev.device_type,
        device_token=raw_token,
        capabilities=dev.capabilities_json,
    )


@router.get("/devices")
def list_devices(
    principal: Principal = Depends(get_current_principal),
    session: Session = Depends(get_db_session),
):
    rows = list(
        session.scalars(
            select(EnrolledDevice)
            .where(EnrolledDevice.owner_id == principal.owner_id)
            .order_by(EnrolledDevice.created_at.desc())
        ).all()
    )
    return {
        "devices": [
            {
                "id": d.id,
                "name": d.name,
                "device_type": d.device_type,
                "capabilities": d.capabilities_json,
                "is_revoked": d.is_revoked,
                "last_seen_at": d.last_seen_at.isoformat() if d.last_seen_at else None,
                "created_at": d.created_at.isoformat(),
            }
            for d in rows
        ]
    }


@router.post("/devices/{device_id}/revoke")
def revoke_device(
    device_id: str,
    principal: Principal = Depends(get_current_principal),
    container: AppContainer = Depends(get_container),
    session: Session = Depends(get_db_session),
):
    dev = session.scalar(
        select(EnrolledDevice).where(
            EnrolledDevice.id == device_id,
            EnrolledDevice.owner_id == principal.owner_id,
        )
    )
    if dev is None:
        raise HTTPException(status_code=404, detail="Device not found.")
    dev.is_revoked = True
    session.flush()
    container.audit.record(
        AuditEvent(
            event_type="device_revoked",
            actor=principal.username,
            action="revoke_device",
            outcome="success",
            risk_level=1,
            resource=dev.id,
        )
    )
    return {"device_id": dev.id, "is_revoked": True, "revoked_at": datetime.now(timezone.utc).isoformat()}
