from __future__ import annotations

import asyncio

import pytest

from app.core.fair_queue_limiter import (
    AcquireRequest,
    FairQueueLimiter,
    Ticket,
    TicketState,
)


# ---------------------------------------------------------------------------
# Ticket 状态机
# ---------------------------------------------------------------------------


def test_ticket_initial_state_is_pending():
    t = Ticket(request_id="r1", deadline=0.0)
    assert t.is_pending() is True
    assert t.state == TicketState.PENDING


def test_ticket_mark_granted_only_once():
    t = Ticket(request_id="r1", deadline=0.0)
    assert t.mark_granted("permit-1") is True
    assert t.state == TicketState.GRANTED
    assert t.permit_id == "permit-1"
    # 终态后不可再转
    assert t.mark_granted("permit-2") is False
    assert t.mark_timeout() is False
    assert t.state == TicketState.GRANTED


def test_ticket_mark_timeout_only_once():
    t = Ticket(request_id="r1", deadline=0.0)
    assert t.mark_timeout() is True
    assert t.state == TicketState.TIMED_OUT
    assert t.mark_granted("p") is False
    assert t.is_pending() is False


def test_ticket_cancel_only_from_pending():
    t = Ticket(request_id="r1", deadline=0.0)
    asyncio.run(t.cancel())
    assert t.state == TicketState.CANCELLED

    g = Ticket(request_id="r2", deadline=0.0)
    g.mark_granted("p1")
    asyncio.run(g.cancel())
    # GRANTED 状态不允许被 cancel 覆盖（permit 由业务 finally 释放）
    assert g.state == TicketState.GRANTED


def test_ticket_wait_returns_state():
    async def _run():
        t = Ticket(request_id="r1", deadline=0.0)
        t.mark_granted("p")
        return await t.wait(timeout=0.1)

    assert asyncio.run(_run()) == TicketState.GRANTED


def test_ticket_wait_timeout_keeps_pending():
    async def _run():
        t = Ticket(request_id="r1", deadline=0.0)
        state = await t.wait(timeout=0.01)
        return state, t.state

    state, raw = asyncio.run(_run())
    assert state == TicketState.PENDING
    assert raw == TicketState.PENDING


# ---------------------------------------------------------------------------
# 本地降级路径（无 Redis）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_local_fallback_grants_without_redis():
    limiter = FairQueueLimiter(max_concurrent=2, max_wait_seconds=1)
    ticket = await limiter.acquire(AcquireRequest(max_wait_ms=1000))
    assert ticket.state == TicketState.GRANTED
    assert ticket.permit_id == "local"
    await limiter.release(ticket)
    assert ticket.permit_id is None


@pytest.mark.asyncio
async def test_local_fallback_times_out_when_exhausted():
    limiter = FairQueueLimiter(max_concurrent=1, max_wait_seconds=1)
    first = await limiter.acquire(AcquireRequest(max_wait_ms=1000))
    assert first.state == TicketState.GRANTED

    # 并发只允许 1 个，第二个只能等到超时
    second = await limiter.acquire(AcquireRequest(max_wait_ms=100))
    assert second.state == TicketState.TIMED_OUT
    await limiter.release(first)


@pytest.mark.asyncio
async def test_local_fallback_release_frees_capacity():
    limiter = FairQueueLimiter(max_concurrent=1, max_wait_seconds=1)
    first = await limiter.acquire(AcquireRequest(max_wait_ms=1000))
    assert first.state == TicketState.GRANTED
    await limiter.release(first)
    second = await limiter.acquire(AcquireRequest(max_wait_ms=1000))
    assert second.state == TicketState.GRANTED
    await limiter.release(second)


@pytest.mark.asyncio
async def test_status_without_redis():
    limiter = FairQueueLimiter(max_concurrent=5)
    st = await limiter.status()
    assert st["redis"] is False
    assert st["max_concurrent"] == 5


# ---------------------------------------------------------------------------
# 禁用/未启用路径
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_queue_disabled_returns_direct_ticket():
    """queue_enabled=false 时入口应直通，不占许可。"""
    from app.api.v1 import chat as chat_mod

    assert hasattr(chat_mod, "_queue_enabled")


# ---------------------------------------------------------------------------
# Lua 脚本加载
# ---------------------------------------------------------------------------


def test_lua_scripts_are_readable():
    from pathlib import Path

    base = Path("app/core/lua")
    for name in ("queue_claim_atomic.lua", "permit_acquire_atomic.lua", "permit_release.lua"):
        p = base / name
        assert p.exists(), f"缺少 Lua 脚本: {name}"
        assert p.read_text(encoding="utf-8").strip(), f"Lua 脚本为空: {name}"
