from __future__ import annotations
from uuid import uuid4
from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.api.deps import arun_chat, get_agent_service, get_rag_service
from app.api.schemas import ChatRequest, ChatResponse
from app.infra.logger import logger
from app.rag.service.stream_pipeline import stream_agent_events, stream_rag_events

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        thread_id = req.thread_id or uuid4().hex
        payload = await arun_chat(req.query, thread_id, req.user_id, req.use_agent)
        return ChatResponse(**payload)
    except Exception as e:
        logger.error(f"chat endpoint error: {e}")
        from fastapi import HTTPException

        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE 流式对话 —— 7 种事件: node_start / node_end / token / tool_start / tool_end / final / error"""
    thread_id = req.thread_id or uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}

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
        generator = stream_agent_events(graph, state, config)
    else:
        graph = get_rag_service().graph
        state = {
            "question": req.query,
            "thread_id": thread_id,
            "user_id": req.user_id,
            "history_summary": "",
        }
        generator = stream_rag_events(graph, state, config)

    return EventSourceResponse(generator)
