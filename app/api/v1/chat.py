from __future__ import annotations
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


async def _enforce_rate_limit(request: Request, key: str) -> None:
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None and not await limiter.acquire(key):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")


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
    """SSE 流式对话 —— 7 种事件: node_start / node_end / token / tool_start / tool_end / final / error"""
    await _enforce_rate_limit(request, req.user_id or "anonymous")
    thread_id = req.thread_id or uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    task_id = request.headers.get("x-task-id") or uuid4().hex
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

    return EventSourceResponse(with_cancellation(task_id, generator))


@router.post("/chat/cancel/{task_id}")
async def cancel_stream(task_id: str, request: Request) -> dict:
    """取消进行中的 SSE 任务 —— 对标 Java StreamTaskManager。"""
    user_id = request.headers.get("x-user-id")
    ok = get_stream_task_manager().cancel(task_id, user_id)
    return {"task_id": task_id, "cancelled": ok}
