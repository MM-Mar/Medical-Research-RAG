from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session
from uuid import uuid4

from app.api.deps import get_db_session
from app.api.schemas import LoginRequest, RegisterRequest, TokenResponse
from app.core.exceptions import AuthenticationError
from app.system.auth.jwt import create_access_token, hash_password, verify_password, verify_token
from app.system.models import User

router = APIRouter(prefix="/auth", tags=["auth"])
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
    user = db.execute(
        select(User).where(User.user_id == payload.get("sub"))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(status_code=401, detail="用户不存在或已禁用")
    return user


def require_role(role: str):
    def _checker(user: User = Depends(get_current_user)) -> User:
        if role not in (user.roles or []) and "admin" not in (user.roles or []):
            raise HTTPException(status_code=403, detail=f"需要角色: {role}")
        return user

    return _checker


@router.post("/register", response_model=TokenResponse)
def register(req: RegisterRequest, db: Session = Depends(get_db_session)) -> TokenResponse:
    exists = db.execute(select(User).where(User.username == req.username)).scalar_one_or_none()
    if exists is not None:
        raise HTTPException(status_code=409, detail="用户名已存在")
    user = User(
        user_id=uuid4().hex,
        username=req.username,
        password_hash=hash_password(req.password),
        roles=["user"],
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return TokenResponse(
        access_token=create_access_token(user.user_id, user.roles),
        user_id=user.user_id,
        roles=user.roles or [],
    )


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest, db: Session = Depends(get_db_session)) -> TokenResponse:
    user = db.execute(select(User).where(User.username == req.username)).scalar_one_or_none()
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="用户已禁用")
    return TokenResponse(
        access_token=create_access_token(user.user_id, user.roles),
        user_id=user.user_id,
        roles=user.roles or [],
    )


@router.get("/me")
def me(user: User = Depends(get_current_user)) -> dict:
    return {"user_id": user.user_id, "username": user.username, "roles": user.roles or []}
