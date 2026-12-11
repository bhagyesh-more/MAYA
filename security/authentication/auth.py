"""MAYA Authentication Service — Single-Owner Credentials, JWT Sessions, and Device Keys."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
from typing import Any, Dict, Optional
import uuid

import jwt


PBKDF2_ITERATIONS = 200_000


def hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hashes a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_hex}${dk.hex()}"


def verify_password(password: str, encoded_hash: str) -> bool:
    """Verifies a plaintext password against a stored PBKDF2 hash in constant time."""
    if not password or not encoded_hash:
        return False
    try:
        algo, iters_s, salt_hex, expected_hex = encoded_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt_hex.encode("utf-8"),
            iters,
        )
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def hash_device_token(raw_token: str) -> str:
    """Produces a SHA-256 hex digest for storing enrolled device tokens securely."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_device_token() -> tuple[str, str]:
    """Generates a new random device bearer token and its SHA-256 hash."""
    raw = f"maya_dev_{secrets.token_urlsafe(32)}"
    return raw, hash_device_token(raw)


@dataclass(frozen=True)
class TokenPayload:
    """Verified JWT token claims."""
    sub: str
    token_type: str
    jti: str
    exp: datetime
    iat: datetime
    device_id: Optional[str] = None
    role: str = "owner"


class AuthService:
    """Handles JWT creation/verification and single-owner credential validation."""

    def __init__(
        self,
        jwt_secret: str,
        algorithm: str = "HS256",
        access_ttl_minutes: int = 60,
        refresh_ttl_days: int = 14,
    ):
        if not jwt_secret or len(jwt_secret) < 16:
            raise ValueError("JWT secret must be at least 16 characters.")
        self._jwt_secret = jwt_secret
        self._algorithm = algorithm
        self._access_ttl = timedelta(minutes=access_ttl_minutes)
        self._refresh_ttl = timedelta(days=refresh_ttl_days)

    def create_access_token(
        self,
        subject: str,
        device_id: Optional[str] = None,
        role: str = "owner",
    ) -> tuple[str, str, datetime]:
        """Creates a signed JWT access token. Returns (token, jti, expires_at)."""
        return self._create_token(
            subject=subject,
            token_type="access",
            ttl=self._access_ttl,
            device_id=device_id,
            role=role,
        )

    def create_refresh_token(
        self,
        subject: str,
        device_id: Optional[str] = None,
        role: str = "owner",
    ) -> tuple[str, str, datetime]:
        """Creates a signed JWT refresh token. Returns (token, jti, expires_at)."""
        return self._create_token(
            subject=subject,
            token_type="refresh",
            ttl=self._refresh_ttl,
            device_id=device_id,
            role=role,
        )

    def _create_token(
        self,
        subject: str,
        token_type: str,
        ttl: timedelta,
        device_id: Optional[str],
        role: str,
    ) -> tuple[str, str, datetime]:
        now = datetime.now(timezone.utc)
        exp = now + ttl
        jti = str(uuid.uuid4())
        claims: Dict[str, Any] = {
            "sub": subject,
            "type": token_type,
            "jti": jti,
            "role": role,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        if device_id:
            claims["device_id"] = device_id
        encoded = jwt.encode(claims, self._jwt_secret, algorithm=self._algorithm)
        return encoded, jti, exp

    def verify_token(self, token: str, expected_type: str = "access") -> TokenPayload:
        """Validates JWT signature, expiration, and token type."""
        try:
            decoded = jwt.decode(
                token,
                self._jwt_secret,
                algorithms=[self._algorithm],
                options={"require": ["sub", "type", "jti", "exp", "iat"]},
            )
        except jwt.PyJWTError as exc:
            raise ValueError(f"Invalid or expired token: {exc}") from exc

        tok_type = decoded.get("type")
        if tok_type != expected_type:
            raise ValueError(f"Unexpected token type '{tok_type}'; expected '{expected_type}'.")

        return TokenPayload(
            sub=str(decoded["sub"]),
            token_type=str(tok_type),
            jti=str(decoded["jti"]),
            exp=datetime.fromtimestamp(int(decoded["exp"]), tz=timezone.utc),
            iat=datetime.fromtimestamp(int(decoded["iat"]), tz=timezone.utc),
            device_id=decoded.get("device_id"),
            role=str(decoded.get("role", "owner")),
        )
