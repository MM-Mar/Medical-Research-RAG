from __future__ import annotations
import functools
import hashlib
import json
import time
from typing import Any, Callable


class IdempotencyStore:
    """幂等存储 —— 进程内 TTL 表（对标 Java IdempotentConsume）。"""

    def __init__(self, ttl: int = 300) -> None:
        self.ttl = ttl
        self._store: dict[str, tuple[float, Any]] = {}

    def _get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        ts, value = entry
        if time.time() - ts > self.ttl:
            self._store.pop(key, None)
            return None
        return value

    def _set(self, key: str, value: Any) -> None:
        self._store[key] = (time.time(), value)


_store = IdempotencyStore()


def idempotent(key_func: Callable[..., str] | None = None):
    """幂等装饰器 —— 相同 key 在 TTL 内直接返回上次结果。"""

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if key_func is not None:
                raw_key = key_func(*args, **kwargs)
            else:
                try:
                    payload = json.dumps([args, kwargs], sort_keys=True, default=str)
                except Exception:
                    payload = repr((args, kwargs))
                raw_key = hashlib.sha256(payload.encode()).hexdigest()
            key = f"{func.__module__}.{func.__qualname__}:{raw_key}"
            cached = _store._get(key)
            if cached is not None:
                return cached
            result = func(*args, **kwargs)
            _store._set(key, result)
            return result

        return wrapper

    return decorator


def clear_idempotency_store() -> None:
    _store._store.clear()
