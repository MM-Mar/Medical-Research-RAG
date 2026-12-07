from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ResultCode:
    SUCCESS = 0
    BAD_REQUEST = 400
    UNAUTHORIZED = 401
    FORBIDDEN = 403
    NOT_FOUND = 404
    RATE_LIMITED = 429
    INTERNAL_ERROR = 500
    SERVICE_UNAVAILABLE = 503


class Result(BaseModel, Generic[T]):
    code: int = Field(default=ResultCode.SUCCESS)
    message: str = Field(default="success")
    data: T | None = None
    request_id: str | None = None
    latency_ms: float | None = None

    @classmethod
    def ok(cls, data: T | None = None, message: str = "success", **kwargs: Any) -> Result[T]:
        return cls(code=ResultCode.SUCCESS, message=message, data=data, **kwargs)

    @classmethod
    def fail(
        cls,
        code: int = ResultCode.INTERNAL_ERROR,
        message: str = "internal error",
        data: T | None = None,
        **kwargs: Any,
    ) -> Result[T]:
        return cls(code=code, message=message, data=data, **kwargs)

    @property
    def is_success(self) -> bool:
        return self.code == ResultCode.SUCCESS