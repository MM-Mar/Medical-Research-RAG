from __future__ import annotations
from datetime import datetime, timedelta, timezone
import bcrypt
import jwt

from app.config import settings
from app.core.exceptions import AuthenticationError


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def create_access_token(user_id: str, roles: list[str] | None = None) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "roles": roles or [],
        "iat": now,
        "exp": now + timedelta(hours=settings.jwt.expire_hours),
    }
    return jwt.encode(payload, settings.jwt.secret, algorithm=settings.jwt.algorithm)


def verify_token(token: str) -> dict:
    try:
        return jwt.decode(token, settings.jwt.secret, algorithms=[settings.jwt.algorithm])
    except jwt.ExpiredSignatureError:
        raise AuthenticationError("Token 已过期")
    except jwt.InvalidTokenError:
        raise AuthenticationError("无效 Token")
