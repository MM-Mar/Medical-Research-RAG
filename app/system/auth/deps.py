from __future__ import annotations
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.core.exceptions import AuthenticationError
from app.system.auth.jwt import verify_token
from app.system.models import User
from app.system.rbac.service import RBACService

_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db_session),
) -> User:
    if creds is None:
        raise HTTPException(status_code=401, detail="缺少认证 Token")
    try:
        payload = verify_token(creds.credentials)
    except AuthenticationError as e:
        raise HTTPException(status_code=401, detail=e.message)
    from sqlalchemy import select

    user = db.execute(select(User).where(User.user_id == payload.get("sub"))).scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="用户不存在或已禁用")
    return user


def require_role(role: str):
    def _checker(user: User = Depends(get_current_user)) -> User:
        if role not in (user.roles or []) and "admin" not in (user.roles or []):
            raise HTTPException(status_code=403, detail=f"需要角色: {role}")
        return user

    return _checker


def require_permission(permission: str):
    def _checker(user: User = Depends(get_current_user)) -> User:
        if not RBACService().has_permission(user, permission):
            raise HTTPException(status_code=403, detail=f"缺少权限: {permission}")
        return user

    return _checker


async def rate_limit_dependency(request: Request, user: User = Depends(get_current_user)) -> User:
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None:
        await limiter.check_or_raise(user.user_id)
    return user
