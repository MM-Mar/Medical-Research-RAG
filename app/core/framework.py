from __future__ import annotations
import threading
import time
from typing import Any

_counter = 0
_lock = threading.Lock()
# 自定义纪元（毫秒）：2024-01-01T00:00:00Z
_EPOCH_MS = 1704067200000


class SnowflakeIdGenerator:
    """雪花 ID 生成器 —— 对标 Java CustomIdentifierGenerator。

    结构：41 位时间戳 | 10 位 worker | 12 位序列。线程安全，同毫秒内序列溢出则等待。
    """

    def __init__(self, worker_id: int = 1, epoch_ms: int = _EPOCH_MS) -> None:
        self.worker_id = worker_id & 0x3FF
        self.epoch_ms = epoch_ms
        self._last_ms = -1
        self._seq = 0
        self._lock = threading.Lock()

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    def next_id(self) -> int:
        with self._lock:
            now = self._now_ms()
            if now < self._last_ms:
                # 时钟回拨：等待追平
                time.sleep((self._last_ms - now) / 1000)
                now = self._now_ms()
            if now == self._last_ms:
                self._seq = (self._seq + 1) & 0xFFF
                if self._seq == 0:
                    while now <= self._last_ms:
                        now = self._now_ms()
            else:
                self._seq = 0
            self._last_ms = now
            return ((now - self.epoch_ms) << 22) | (self.worker_id << 12) | self._seq

    def next_str(self) -> str:
        return str(self.next_id())


class ContextVarState:
    """请求上下文（用户/租户）—— 对标 Java UserContext / LoginUser。"""

    def __init__(self) -> None:
        from contextvars import ContextVar

        self._user_id: ContextVar[str | None] = ContextVar("user_id", default=None)
        self._tenant_id: ContextVar[str | None] = ContextVar("tenant_id", default=None)
        self._trace_id: ContextVar[str | None] = ContextVar("trace_id", default=None)

    def set_user(self, user_id: str | None, tenant_id: str | None = None) -> None:
        self._user_id.set(user_id)
        self._tenant_id.set(tenant_id)

    @property
    def user_id(self) -> str | None:
        return self._user_id.get()

    @property
    def tenant_id(self) -> str | None:
        return self._tenant_id.get()

    def set_trace(self, trace_id: str | None) -> None:
        self._trace_id.set(trace_id)

    @property
    def trace_id(self) -> str | None:
        return self._trace_id.get()

    def clear(self) -> None:
        self._user_id.set(None)
        self._tenant_id.set(None)
        self._trace_id.set(None)


context_state = ContextVarState()
_snowflake: SnowflakeIdGenerator | None = None


def get_id_generator() -> SnowflakeIdGenerator:
    global _snowflake
    if _snowflake is None:
        _snowflake = SnowflakeIdGenerator()
    return _snowflake


class StreamTaskManager:
    """SSE 流式任务管理 —— 对标 Java StreamTaskManager。

    本地任务表 + TTL；支持取消（协作式，生成器侧检查 cancelled）。
    """

    def __init__(self, ttl: float = 1800.0, max_tasks: int = 1000) -> None:
        self.ttl = ttl
        self.max_tasks = max_tasks
        self._tasks: dict[str, dict[str, Any]] = {}

    def _prune(self) -> None:
        now = time.time()
        expired = [tid for tid, t in self._tasks.items() if now - t["created_at"] > self.ttl]
        for tid in expired:
            self._tasks.pop(tid, None)
        if len(self._tasks) > self.max_tasks:
            for tid in list(self._tasks)[: len(self._tasks) - self.max_tasks]:
                self._tasks.pop(tid, None)

    def register(self, task_id: str, requester: str | None = None) -> dict[str, Any]:
        self._prune()
        task = {
            "task_id": task_id,
            "requester": requester,
            "created_at": time.time(),
            "cancelled": False,
        }
        self._tasks[task_id] = task
        return task

    def cancel(self, task_id: str, requester: str | None = None) -> bool:
        task = self._tasks.get(task_id)
        if task is None:
            return False
        if requester is not None and task.get("requester") not in (None, requester):
            return False
        task["cancelled"] = True
        return True

    def is_cancelled(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        return bool(task and task.get("cancelled"))

    def finish(self, task_id: str) -> None:
        self._tasks.pop(task_id, None)

    def list_active(self) -> list[dict[str, Any]]:
        self._prune()
        return list(self._tasks.values())


_task_manager: StreamTaskManager | None = None


def get_stream_task_manager() -> StreamTaskManager:
    global _task_manager
    if _task_manager is None:
        _task_manager = StreamTaskManager()
    return _task_manager
