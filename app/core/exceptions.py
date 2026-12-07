from __future__ import annotations


class BaseError(Exception):
    code: int = 500
    message: str = "internal error"

    def __init__(self, message: str | None = None, code: int | None = None) -> None:
        super().__init__(message or self.message)
        self.message = message or self.message
        if code is not None:
            self.code = code


class ClientError(BaseError):
    code = 400
    message = "bad request"


class ValidationError(ClientError):
    code = 422
    message = "validation failed"


class AuthenticationError(ClientError):
    code = 401
    message = "authentication failed"


class AuthorizationError(ClientError):
    code = 403
    message = "forbidden"


class NotFoundError(ClientError):
    code = 404
    message = "resource not found"


class RateLimitedError(ClientError):
    code = 429
    message = "rate limit exceeded"


class ServiceError(BaseError):
    code = 500
    message = "service error"


class RemoteServiceError(ServiceError):
    code = 502
    message = "remote service unavailable"


class CircuitOpenError(ServiceError):
    code = 503
    message = "circuit breaker open"