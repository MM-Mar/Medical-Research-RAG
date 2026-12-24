from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.api.schemas import LoginRequest, RegisterRequest, TokenResponse
from app.system.auth.deps import get_current_user
from app.system.auth.jwt import create_access_token, hash_password, verify_password
from app.system.dao import UserDAO

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse)
def register(req: RegisterRequest, db: Session = Depends(get_db_session)) -> TokenResponse:
    dao = UserDAO(db)
    if dao.get_by_username(req.username) is not None:
        raise HTTPException(status_code=409, detail="用户名已存在")
    user = dao.create_user(req.username, hash_password(req.password), roles=["user"])
    return TokenResponse(
        access_token=create_access_token(user.user_id, user.roles or []),
        user_id=user.user_id,
        roles=user.roles or [],
    )


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest, db: Session = Depends(get_db_session)) -> TokenResponse:
    dao = UserDAO(db)
    user = dao.get_by_username(req.username)
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="用户已禁用")
    return TokenResponse(
        access_token=create_access_token(user.user_id, user.roles or []),
        user_id=user.user_id,
        roles=user.roles or [],
    )


@router.get("/me")
def me(user=Depends(get_current_user)) -> dict:
    return {
        "user_id": user.user_id,
        "username": user.username,
        "roles": user.roles or [],
        "is_admin": "admin" in (user.roles or []),
    }
