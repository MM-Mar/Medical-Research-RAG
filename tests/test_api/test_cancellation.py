from __future__ import annotations

import pytest

from app.rag.service.cancellation import with_cancellation
from app.core.framework import get_stream_task_manager


@pytest.mark.asyncio
async def test_with_cancellation_passthrough():
    manager = get_stream_task_manager()
    manager.register("ok-task", "u1")

    async def _gen():
        yield {"event": "token", "data": "a"}
        yield {"event": "final", "data": "{}"}

    out = [e async for e in with_cancellation("ok-task", _gen())]
    assert [e["event"] for e in out] == ["token", "final"]
    # 结束后任务从表里移除
    assert manager.is_cancelled("ok-task") is False


@pytest.mark.asyncio
async def test_with_cancellation_stops_on_cancel():
    manager = get_stream_task_manager()
    manager.register("cancel-task", "u1")

    async def _gen():
        manager.cancel("cancel-task", "u1")
        yield {"event": "token", "data": "a"}
        yield {"event": "token", "data": "b"}
        yield {"event": "final", "data": "{}"}

    out = [e async for e in with_cancellation("cancel-task", _gen())]
    assert out[-1]["event"] == "error"
    assert "cancelled" in out[-1]["data"]
    assert "final" not in [e["event"] for e in out]


@pytest.mark.asyncio
async def test_with_cancellation_finishes_task():
    manager = get_stream_task_manager()
    manager.register("finish-task", "u1")

    async def _gen():
        yield {"event": "token", "data": "a"}

    [e async for e in with_cancellation("finish-task", _gen())]
    active = [t["task_id"] for t in manager.list_active()]
    assert "finish-task" not in active
