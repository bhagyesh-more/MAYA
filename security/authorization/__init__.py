"""MAYA Authorization Package."""

from security.authorization.policy import (
    PROTECTED_SECURITY_PATHS,
    Principal,
    assert_owner_principal,
    is_protected_path,
)

__all__ = [
    "PROTECTED_SECURITY_PATHS",
    "Principal",
    "assert_owner_principal",
    "is_protected_path",
]
