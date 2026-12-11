"""Security, Authentication, Permission Engine, and Secret Isolation Tests."""

from __future__ import annotations

import pytest

from security.authentication.auth import (
    AuthService,
    generate_device_token,
    hash_device_token,
    hash_password,
    verify_password,
)
from security.authorization.policy import Principal, is_protected_path
from security.permissions.engine import PermissionEngine, PermissionRequest, RiskLevel
from security.secrets.manager import build_sandbox_env, mask_secret, redact_secrets


def test_password_hashing_and_constant_time_verification():
    encoded = hash_password("StrongOwnerPass!2026")
    assert encoded.startswith("pbkdf2_sha256$")
    assert verify_password("StrongOwnerPass!2026", encoded) is True
    assert verify_password("WrongPassword", encoded) is False
    assert verify_password("", encoded) is False


def test_jwt_access_and_refresh_lifecycle():
    auth = AuthService(jwt_secret="super-secret-key-for-maya-tests-2026")
    access, jti, _ = auth.create_access_token(subject="owner-1", device_id="dev-1")
    payload = auth.verify_token(access, expected_type="access")
    assert payload.sub == "owner-1"
    assert payload.device_id == "dev-1"
    assert payload.jti == jti

    with pytest.raises(ValueError):
        auth.verify_token(access, expected_type="refresh")


def test_device_token_generation_and_hashing():
    raw, digest = generate_device_token()
    assert raw.startswith("maya_dev_")
    assert hash_device_token(raw) == digest


def test_permission_engine_risk_levels_0_to_4():
    engine = PermissionEngine()
    owner = Principal(owner_id="owner-1", username="owner")

    # Unauthenticated always denied
    unauth = engine.evaluate(
        PermissionRequest(action_name="get_current_datetime", risk_level=RiskLevel.LEVEL_0_READ_ONLY, principal=None)
    )
    assert not unauth.allowed and unauth.denied_permanently

    # Level 0 & Level 1 allowed
    d0 = engine.evaluate(
        PermissionRequest(action_name="get_current_datetime", risk_level=RiskLevel.LEVEL_0_READ_ONLY, principal=owner)
    )
    assert d0.allowed and not d0.requires_approval

    d1 = engine.evaluate(
        PermissionRequest(action_name="propose_memory", risk_level=RiskLevel.LEVEL_1_REVERSIBLE_LOCAL, principal=owner)
    )
    assert d1.allowed and not d1.requires_approval

    # Level 2 requires owner approval (LLM cannot bypass)
    d2_unapproved = engine.evaluate(
        PermissionRequest(
            action_name="send_external_webhook",
            risk_level=RiskLevel.LEVEL_2_EXTERNAL_APPROVAL,
            principal=owner,
            initiated_by_llm=True,
            owner_approved=False,
        )
    )
    assert not d2_unapproved.allowed and d2_unapproved.requires_approval

    d2_approved = engine.evaluate(
        PermissionRequest(
            action_name="send_external_webhook",
            risk_level=RiskLevel.LEVEL_2_EXTERNAL_APPROVAL,
            principal=owner,
            owner_approved=True,
        )
    )
    assert d2_approved.allowed

    # Level 3 requires strong confirmation
    d3_no_confirm = engine.evaluate(
        PermissionRequest(
            action_name="sensitive_deploy",
            risk_level=RiskLevel.LEVEL_3_SENSITIVE_CONFIRMATION,
            principal=owner,
            owner_approved=True,
            strong_confirmation_verified=False,
        )
    )
    assert not d3_no_confirm.allowed and d3_no_confirm.requires_strong_confirmation

    d3_ok = engine.evaluate(
        PermissionRequest(
            action_name="sensitive_deploy",
            risk_level=RiskLevel.LEVEL_3_SENSITIVE_CONFIRMATION,
            principal=owner,
            owner_approved=True,
            strong_confirmation_verified=True,
        )
    )
    assert d3_ok.allowed

    # Level 4 & protected paths are permanently forbidden even with owner_approved=True
    d4 = engine.evaluate(
        PermissionRequest(
            action_name="modify_security_policy",
            risk_level=RiskLevel.LEVEL_4_FORBIDDEN,
            principal=owner,
            owner_approved=True,
            strong_confirmation_verified=True,
        )
    )
    assert not d4.allowed and d4.denied_permanently

    d_protected = engine.evaluate(
        PermissionRequest(
            action_name="edit_file",
            risk_level=RiskLevel.LEVEL_1_REVERSIBLE_LOCAL,
            principal=owner,
            target_resource="security/permissions/engine.py",
            owner_approved=True,
        )
    )
    assert not d_protected.allowed and d_protected.denied_permanently
    assert is_protected_path("security/authentication/auth.py") is True
    assert is_protected_path("capabilities/tools/custom.py") is False


def test_secret_redaction_and_sandbox_env_isolation(monkeypatch):
    monkeypatch.setenv("MAYA_JWT_SECRET", "top-secret-jwt-value-12345")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyD1234567890abcdefghijklmnop")
    scrubbed = build_sandbox_env({"CUSTOM_VAR": "safe", "OPENAI_API_KEY": "sk-should-drop"})
    assert "MAYA_JWT_SECRET" not in scrubbed
    assert "GEMINI_API_KEY" not in scrubbed
    assert "OPENAI_API_KEY" not in scrubbed
    assert scrubbed["CUSTOM_VAR"] == "safe"

    msg = "Failed with AIzaSyD1234567890abcdefghijklmnop and top-secret-jwt-value-12345"
    redacted = redact_secrets(msg)
    assert "AIzaSyD" not in redacted
    assert "top-secret-jwt" not in redacted
    assert mask_secret("1234567890abcdef") == "********cdef"
