from __future__ import annotations

import pytest

from app.infra.db import Base, ensure_tables, get_session_factory
from app.system.models import User
from app.system.rbac.service import RBACService, ROLE_PERMISSIONS


def test_role_permissions_table():
    assert "*" in ROLE_PERMISSIONS["admin"]
    assert "chat" in ROLE_PERMISSIONS["user"]
    assert "ingest" in ROLE_PERMISSIONS["researcher"]


def test_permissions_for_roles_union():
    perms = RBACService.permissions_for_roles(["researcher", "user"])
    assert "ingest" in perms
    assert "chat" in perms


def test_has_permission_without_roles():
    class _U:
        roles = None

    assert RBACService().has_permission(_U(), "chat") is False


def test_assign_role_requires_db():
    assert RBACService().assign_role("u", "admin") is False


def test_assign_role_with_db():
    ensure_tables()
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        from uuid import uuid4

        user = User(user_id=uuid4().hex, username=f"rbac_{uuid4().hex[:8]}", password_hash="h", roles=["user"])
        db.add(user)
        db.commit()
        svc = RBACService(db)
        assert svc.assign_role(user.user_id, "researcher") is True
        db.refresh(user)
        assert "researcher" in user.roles
        # 重复分配幂等
        assert svc.assign_role(user.user_id, "researcher") is True
        assert user.roles.count("researcher") == 1
        # 未知角色 / 不存在用户
        assert svc.assign_role(user.user_id, "not-a-role") is False
        assert svc.assign_role("missing-user", "admin") is False
    finally:
        db.close()
