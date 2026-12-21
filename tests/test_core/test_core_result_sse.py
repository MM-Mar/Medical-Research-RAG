from __future__ import annotations

import asyncio

import pytest

from app.core.result import Result, ResultCode
from app.core.sse import RagTraceContext, SSEEvent, TraceNode, get_current_trace, set_current_trace, sse_event
from app.core.exceptions import (
    AuthenticationError,
    BaseError,
    ClientError,
    NotFoundError,
    RateLimitedError,
    ServiceError,
)


# ---------- result ----------

def test_result_ok_and_fail():
    ok = Result.ok({"a": 1})
    assert ok.is_success is True
    assert ok.code == ResultCode.SUCCESS
    assert ok.data == {"a": 1}

    fail = Result.fail(code=ResultCode.NOT_FOUND, message="missing")
    assert fail.is_success is False
    assert fail.code == 404
    assert fail.message == "missing"


def test_result_typed():
    r: Result[int] = Result.ok(42, message="done", request_id="req-1", latency_ms=1.5)
    assert r.data == 42
    assert r.request_id == "req-1"


# ---------- exceptions ----------

def test_exception_hierarchy_and_codes():
    assert issubclass(ClientError, BaseError)
    assert issubclass(ServiceError, BaseError)
    assert AuthenticationError().code == 401
    assert NotFoundError().code == 404
    assert RateLimitedError().code == 429

    e = NotFoundError("nope", code=410)
    assert e.code == 410
    assert e.message == "nope"
    assert str(e) == "nope"


# ---------- sse ----------

def test_sse_event_format_full():
    ev = SSEEvent(event="token", data="hello\nworld", id="1", retry=3000)
    out = ev.format()
    assert "id: 1" in out
    assert "event: token" in out
    assert "data: hello" in out
    assert "data: world" in out
    assert "retry: 3000" in out
    assert out.endswith("\n\n")


def test_sse_event_helper_dict_data():
    out = sse_event("final", {"answer": "x"})
    assert out.startswith("event: final\n")
    assert '"answer": "x"' in out


def test_sse_event_helper_string_passthrough():
    out = sse_event("token", "abc")
    assert out == "event: token\ndata: abc\n\n"


def test_sse_event_none_data():
    out = sse_event("ping")
    assert "event: ping" in out
    assert "data:" not in out


def test_trace_context_record_and_latency():
    ctx = RagTraceContext(thread_id="t1", user_id="u1")
    node = ctx.enter("normalize", "q")
    ctx.exit(node, "ok")
    assert node.latency_ms is not None
    ctx.record("generate", "in", "out")
    assert len(ctx.nodes) == 2
    assert ctx.total_latency_ms is not None
    assert ctx.nodes[-1].output_summary == "out"


def test_trace_context_var():
    assert get_current_trace() is None
    ctx = RagTraceContext()
    set_current_trace(ctx)
    assert get_current_trace() is ctx
    set_current_trace(None)


def test_trace_node_latency_none_until_end():
    node = TraceNode(name="x")
    assert node.latency_ms is None
    assert TraceNode(name="y").children == []
