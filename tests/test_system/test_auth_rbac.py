from __future__ import annotations

import pytest

from app.system.audit import audit_log, get_audit_logs
from app.system.auth.jwt import (
    create_access_token,
    hash_password,
    verify_password,
    verify_token,
)
from app.system.rbac.service import RBACService
from app.core.exceptions import AuthenticationError


def test_password_hash_and_verify():
    h = hash_password("secret123")
    assert h != "secret123"
    assert verify_password("secret123", h)
    assert not verify_password("wrong", h)


def test_jwt_roundtrip():
    token = create_access_token("user-1", ["admin"])
    payload = verify_token(token)
    assert payload["sub"] == "user-1"
    assert payload["roles"] == ["admin"]


def test_jwt_invalid():
    with pytest.raises(AuthenticationError):
        verify_token("not-a-token")


def test_rbac_permissions():
    svc = RBACService()

    class _U:
        roles = ["researcher"]

    u = _U()
    assert svc.has_permission(u, "chat")
    assert svc.has_permission(u, "ingest")
    assert not svc.has_permission(u, "admin:everything")

    class _Admin:
        roles = ["admin"]

    assert svc.has_permission(_Admin(), "anything")


def test_audit_log():
    @audit_log("test-action")
    def boom(x):
        if x == 0:
            raise ValueError("bad")
        return x * 2

    assert boom(2) == 4
    with pytest.raises(ValueError):
        boom(0)
    actions = [a["action"] for a in get_audit_logs()]
    assert "test-action" in actions
