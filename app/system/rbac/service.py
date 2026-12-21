from __future__ import annotations
from typing import Any

from app.system.dao import UserDAO

# 内置角色 → 权限清单（对标 Java RBAC Role/Permission）
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "admin": {"*"},
    "researcher": {"chat", "conversation:read", "conversation:write", "ingest", "eval"},
    "user": {"chat", "conversation:read", "conversation:write"},
}


class RBACService:
    """RBAC 权限检查 —— 对标 Java RBAC。"""

    def __init__(self, db=None) -> None:
        self.db = db

    @staticmethod
    def permissions_for_roles(roles: list[str] | None) -> set[str]:
        perms: set[str] = set()
        for role in roles or []:
            perms.update(ROLE_PERMISSIONS.get(role, set()))
        return perms

    def has_permission(self, user: Any, permission: str) -> bool:
        roles = getattr(user, "roles", None) or []
        perms = self.permissions_for_roles(roles)
        return "*" in perms or permission in perms

    def assign_role(self, user_id: str, role: str) -> bool:
        if self.db is None or role not in ROLE_PERMISSIONS:
            return False
        dao = UserDAO(self.db)
        user = dao.get_by_user_id(user_id)
        if user is None:
            return False
        roles = list(user.roles or [])
        if role not in roles:
            roles.append(role)
        user.roles = roles
        self.db.commit()
        return True
