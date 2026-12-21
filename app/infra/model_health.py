from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class ModelHealth:
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    open_until: float = 0.0
    half_open_in_flight: bool = False

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "failures": self.failures,
            "open_until": self.open_until,
            "half_open_in_flight": self.half_open_in_flight,
        }


class ModelHealthStore:
    """模型健康状态 + 熔断 —— 对标 Java ModelHealthStore。

    CLOSED → 连续失败达到阈值 → OPEN（冷却 window 秒）→ HALF_OPEN（放行一个探测）。
    """

    def __init__(self, failure_threshold: int = 3, open_window: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.open_window = open_window
        self._health: dict[str, ModelHealth] = {}
        self._lock = threading.RLock()

    def _get(self, model_id: str) -> ModelHealth:
        if model_id not in self._health:
            self._health[model_id] = ModelHealth()
        return self._health[model_id]

    def is_unavailable(self, model_id: str) -> bool:
        with self._lock:
            h = self._health.get(model_id)
            if h is None:
                return False
            now = time.time()
            if h.state == CircuitState.OPEN and h.open_until > now:
                return True
            if h.state == CircuitState.HALF_OPEN and h.half_open_in_flight:
                return True
            return False

    def allow_call(self, model_id: str) -> bool:
        """返回 False 表示熔断拒绝调用。"""
        with self._lock:
            h = self._get(model_id)
            now = time.time()
            if h.state == CircuitState.OPEN:
                if h.open_until > now:
                    return False
                h.state = CircuitState.HALF_OPEN
                h.half_open_in_flight = True
                return True
            if h.state == CircuitState.HALF_OPEN:
                if h.half_open_in_flight:
                    return False
                h.half_open_in_flight = True
            return True

    def record_success(self, model_id: str) -> None:
        with self._lock:
            h = self._get(model_id)
            h.state = CircuitState.CLOSED
            h.failures = 0
            h.open_until = 0.0
            h.half_open_in_flight = False

    def record_failure(self, model_id: str) -> None:
        with self._lock:
            h = self._get(model_id)
            h.failures += 1
            h.half_open_in_flight = False
            if h.failures >= self.failure_threshold:
                h.state = CircuitState.OPEN
                h.open_until = time.time() + self.open_window

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {model_id: h.to_dict() for model_id, h in self._health.items()}

    def reset(self, model_id: str | None = None) -> None:
        with self._lock:
            if model_id is None:
                self._health.clear()
            else:
                self._health.pop(model_id, None)


_store: ModelHealthStore | None = None


def get_health_store() -> ModelHealthStore:
    global _store
    if _store is None:
        _store = ModelHealthStore()
    return _store


@dataclass
class ProbeResult:
    first_packet_ms: float | None
    ok: bool
    error: str | None = None


class FirstPacketProbe:
    """首包探测 —— 对标 Java LlmFirstPacketProbe。

    对同步/异步流式生成器测量首 token 延迟，超时或异常即判定不可用。
    """

    def probe_sync(
        self, stream_factory: Callable[[], object], timeout: float = 3.0
    ) -> ProbeResult:
        start = time.time()
        try:
            stream = stream_factory()
            for _ in stream:  # type: ignore[union-attr]
                elapsed = (time.time() - start) * 1000
                return ProbeResult(first_packet_ms=elapsed, ok=elapsed <= timeout * 1000)
            return ProbeResult(first_packet_ms=None, ok=False, error="empty stream")
        except Exception as e:
            return ProbeResult(first_packet_ms=None, ok=False, error=str(e))

    async def probe_async(
        self, astream_factory: Callable[[], object], timeout: float = 3.0
    ) -> ProbeResult:
        import asyncio

        start = time.time()

        async def _run() -> ProbeResult:
            stream = astream_factory()
            async for _ in stream:  # type: ignore[union-attr]
                elapsed = (time.time() - start) * 1000
                return ProbeResult(first_packet_ms=elapsed, ok=elapsed <= timeout * 1000)
            return ProbeResult(first_packet_ms=None, ok=False, error="empty stream")

        try:
            return await asyncio.wait_for(_run(), timeout=timeout)
        except Exception as e:
            return ProbeResult(first_packet_ms=None, ok=False, error=str(e))
