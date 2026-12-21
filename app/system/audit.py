from __future__ import annotations
import functools
from typing import Any, Callable

from app.infra.logger import logger

_AUDIT_LOG: list[dict[str, Any]] = []


def get_audit_logs() -> list[dict[str, Any]]:
    return list(_AUDIT_LOG)


def audit_log(action: str | None = None):
    """审计日志装饰器 —— 对标 Java @BizLog AOP。"""

    def decorator(func: Callable) -> Callable:
        name = action or func.__name__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            import time

            t0 = time.time()
            try:
                result = func(*args, **kwargs)
                status = "ok"
                return result
            except Exception as e:
                status = "error"
                logger.warning(f"[audit] {name} failed: {e}")
                raise
            finally:
                _AUDIT_LOG.append(
                    {
                        "action": name,
                        "status": status,
                        "elapsed_ms": round((time.time() - t0) * 1000, 2),
                    }
                )
                if len(_AUDIT_LOG) > 1000:
                    del _AUDIT_LOG[: len(_AUDIT_LOG) - 1000]

        return wrapper

    return decorator
