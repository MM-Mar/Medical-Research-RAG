from __future__ import annotations
import json
from typing import Any
from uuid import uuid4
from fastapi import APIRouter, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from app.api.deps import arun_chat, get_agent_service, get_rag_service
from app.api.schemas import ChatRequest, ChatResponse
from app.core.framework import get_stream_task_manager
from app.infra.logger import logger
from app.rag.service.cancellation import with_cancellation
from app.rag.service.stream_pipeline import stream_agent_events, stream_rag_events

router = APIRouter(tags=["chat"])

REJECT_MESSAGE = "系统繁忙，请稍后再试"


async def _enforce_rate_limit(request: Request, key: str) -> None:
    """令牌桶限流（非流式入口 / 排队关闭时的兜底）。"""
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None and not await limiter.acquire(key):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")


def _queue_enabled() -> bool:
    from app.config import settings

    return bool(settings.rate_limit.queue_enabled)


async def _acquire_queue_slot(thread_id: str, task_id: str) -> tuple[Any, bool]:
    """排队抢占一个并发许可。

    返回 (ticket, granted)：granted=False 表示排队超时，调用方应走拒绝话术。
    ticket 为 None 表示排队未启用（直通）。
    """
    if not _queue_enabled():
        return None, True
    from app.config import settings
    from app.core.fair_queue_limiter import AcquireRequest, get_fair_queue_limiter

    limiter = get_fair_queue_limiter()
    req = AcquireRequest(max_wait_ms=settings.rate_limit.queue_max_wait_seconds * 1000)
    ticket = await limiter.acquire(req)
    # 等待结果：入队时可能立即 granted，也可能进入轮询
    state = await ticket.wait(timeout=settings.rate_limit.queue_max_wait_seconds + 1)
    if state == "granted":
        logger.info(f"[queue] 放行 task_id={task_id}")
        return ticket, True
    logger.info(f"[queue] 排队超时/取消 task_id={task_id} state={state}")
    return ticket, False


def _reject_stream(generator_name: str, thread_id: str, message: str = REJECT_MESSAGE):
    """排队拒绝的 SSE 事件流：reject → final，保证前端收到终止事件不悬挂。"""

    async def _gen():
        payload = {
            "answer": message,
            "citations": [],
            "guard_decision": "rejected",
            "guard_message": message,
            "thread_id": thread_id,
        }
        yield {"event": "reject", "data": json.dumps({"message": message}, ensure_ascii=False)}
        yield {"event": "final", "data": json.dumps(payload, ensure_ascii=False)}

    return _gen()


async def _release_after(generator: Any, ticket: Any):
    """包装生成器：无论正常结束、异常还是被取消，都释放排队许可。"""
    try:
        async for event in generator:
            yield event
    finally:
        if ticket is not None:
            try:
                from app.core.fair_queue_limiter import get_fair_queue_limiter

                await get_fair_queue_limiter().release(ticket)
            except Exception as e:
                logger.debug(f"[queue] 释放许可失败: {e}")


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    try:
        await _enforce_rate_limit(request, req.user_id or "anonymous")
        thread_id = req.thread_id or uuid4().hex
        payload = await arun_chat(req.query, thread_id, req.user_id, req.use_agent)
        return ChatResponse(**payload)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"chat endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """SSE 流式对话 —— 事件: node_start / node_end / token / tool_start / tool_end / reject / final / error"""
    thread_id = req.thread_id or uuid4().hex
    task_id = request.headers.get("x-task-id") or uuid4().hex

    # 分布式排队限流：并发满则排队，排队超时走拒绝话术；Redis 不可用时自动降级本地信号量
    ticket, granted = await _acquire_queue_slot(thread_id, task_id)
    if not granted:
        return EventSourceResponse(_reject_stream("rag", thread_id))

    config = {"configurable": {"thread_id": thread_id}}
    get_stream_task_manager().register(task_id, req.user_id)

    from app.rag.memory import get_memory_service

    history_summary = ""
    try:
        messages = get_memory_service().load(thread_id, req.user_id)
        history_summary = "\n".join(
            m.content for m in messages if getattr(m, "role", None) and m.role.value == "system"
        )
    except Exception:
        history_summary = ""

    if req.use_agent:
        graph = get_agent_service().graph
        state = {
            "current_query": req.query,
            "messages": [],
            "max_iterations": 3,
            "iteration_count": 0,
            "thread_id": thread_id,
            "user_id": req.user_id,
        }
        generator: Any = stream_agent_events(graph, state, config)
    else:
        graph = get_rag_service().graph
        state = {
            "question": req.query,
            "thread_id": thread_id,
            "user_id": req.user_id,
            "history_summary": history_summary,
        }
        generator = stream_rag_events(graph, state, config)

    # 拦截 final 事件并落库（会话列表 / 历史消息可见）
    generator = _persist_stream_turn(generator, thread_id, req.user_id, req.query)
    # 业务结束/异常/取消都释放许可：_release_after 包裹最外层，
    # 保证 SSE 断开被取消时外层 finally 仍能执行（内层生成器不一定被立即 close）
    return EventSourceResponse(_release_after(with_cancellation(task_id, generator), ticket))


async def _persist_stream_turn(generator: Any, thread_id: str, user_id: str | None, query: str):
    import json

    from app.api.deps import persist_turn

    final_payload: dict[str, Any] | None = None
    try:
        async for event in generator:
            if event.get("event") == "final":
                try:
                    final_payload = json.loads(event.get("data") or "{}")
                except Exception:
                    final_payload = None
            yield event
    finally:
        if final_payload is not None:
            persist_turn(
                thread_id,
                user_id,
                query,
                final_payload.get("answer", "") or "",
                guard_decision=final_payload.get("guard_decision"),
                citations=final_payload.get("citations"),
            )


@router.post("/chat/cancel/{task_id}")
async def cancel_stream(task_id: str, request: Request) -> dict:
    """取消进行中的 SSE 任务 —— 对标 Java StreamTaskManager。"""
    user_id = request.headers.get("x-user-id")
    ok = get_stream_task_manager().cancel(task_id, user_id)
    return {"task_id": task_id, "cancelled": ok}
