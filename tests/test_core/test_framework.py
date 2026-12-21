from __future__ import annotations

import time

import pytest

from app.core.framework import (
    SnowflakeIdGenerator,
    StreamTaskManager,
    context_state,
    get_id_generator,
)
from app.infra.model_health import FirstPacketProbe, ModelHealthStore


# ---------- infra: 熔断 + 首包探测 ----------

def test_health_store_opens_after_threshold():
    store = ModelHealthStore(failure_threshold=2, open_window=10)
    assert store.allow_call("m") is True
    store.record_failure("m")
    assert store.is_unavailable("m") is False
    store.record_failure("m")
    assert store.is_unavailable("m") is True
    assert store.allow_call("m") is False


def test_health_store_half_open_after_window():
    store = ModelHealthStore(failure_threshold=1, open_window=0.05)
    store.record_failure("m")
    time.sleep(0.06)
    assert store.allow_call("m") is True  # 进入半开，放行一个探测
    assert store.allow_call("m") is False  # 探测在途
    store.record_success("m")
    assert store.is_unavailable("m") is False


def test_health_store_reset():
    store = ModelHealthStore(failure_threshold=1)
    store.record_failure("m")
    store.reset()
    assert store.snapshot() == {}


def test_first_packet_probe_sync():
    probe = FirstPacketProbe()
    result = probe.probe_sync(lambda: iter(["token"]))
    assert result.ok is True
    assert result.first_packet_ms is not None


def test_first_packet_probe_error():
    probe = FirstPacketProbe()

    def _boom():
        raise RuntimeError("cannot connect")

    result = probe.probe_sync(_boom)
    assert result.ok is False
    assert "cannot connect" in (result.error or "")


@pytest.mark.asyncio
async def test_first_packet_probe_async():
    probe = FirstPacketProbe()

    async def _gen():
        yield "token"

    result = await probe.probe_async(_gen)
    assert result.ok is True


# ---------- framework: 雪花 ID / 上下文 / 任务管理 ----------

def test_snowflake_monotonic():
    gen = SnowflakeIdGenerator(worker_id=7)
    ids = [gen.next_id() for _ in range(100)]
    assert all(isinstance(i, int) for i in ids)
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)
    assert gen.next_str().isdigit()


def test_snowflake_worker_bits():
    a = SnowflakeIdGenerator(worker_id=1).next_id()
    b = SnowflakeIdGenerator(worker_id=2).next_id()
    assert a != b


def test_context_state():
    context_state.set_user("u1", "t1")
    context_state.set_trace("trace-1")
    assert context_state.user_id == "u1"
    assert context_state.tenant_id == "t1"
    assert context_state.trace_id == "trace-1"
    context_state.clear()
    assert context_state.user_id is None


def test_stream_task_manager_owner_check():
    manager = StreamTaskManager()
    manager.register("task-1", "u1")
    assert manager.cancel("task-1", "u2") is False
    assert manager.is_cancelled("task-1") is False
    assert manager.cancel("task-1", "u1") is True
    assert manager.is_cancelled("task-1") is True
    manager.finish("task-1")
    assert manager.list_active() == []


def test_stream_task_manager_prune():
    manager = StreamTaskManager(ttl=0.01)
    manager.register("old", "u1")
    time.sleep(0.02)
    manager._prune()
    assert manager.list_active() == []


def test_get_id_generator_singleton():
    assert get_id_generator() is get_id_generator()
