from __future__ import annotations
from typing import Any
from app.rag.service.graph import RAGService
from app.agent.multi_agent_graph import AgentService

_rag_service: RAGService | None = None
_agent_service: AgentService | None = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service


def get_agent_service() -> AgentService:
    global _agent_service
    if _agent_service is None:
        _agent_service = AgentService()
    return _agent_service


def get_db_session():
    from app.infra.db import ensure_tables, get_session_factory

    ensure_tables()
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def run_chat(query: str, thread_id: str | None, user_id: str | None, use_agent: bool) -> dict[str, Any]:
    """统一非流式对话入口，返回 {answer, guard_decision, guard_message, citations, thread_id}。"""
    if use_agent:
        result = get_agent_service().query(query, thread_id=thread_id)
        return {
            "answer": result.get("final_answer", "") or "",
            "guard_decision": result.get("guard_decision", "pass"),
            "guard_message": result.get("guard_message"),
            "citations": result.get("researcher_citations", []) or [],
            "thread_id": thread_id,
        }
    result = get_rag_service().query(query, thread_id=thread_id, user_id=user_id)
    guard = result.get("guard_result")
    payload = {
        "answer": result.get("answer", "") or "",
        "guard_decision": guard.decision if guard else "pass",
        "guard_message": guard.message if guard else None,
        "citations": result.get("citations", []) or [],
        "thread_id": thread_id,
    }
    _remember_turn(thread_id, user_id, query, payload)
    return payload


async def arun_chat(query: str, thread_id: str | None, user_id: str | None, use_agent: bool) -> dict[str, Any]:
    """异步非流式对话入口 —— RAG 路径直接 await 异步图，避免阻塞事件循环。"""
    if use_agent:
        return run_chat(query, thread_id, user_id, use_agent)
    result = await get_rag_service().aquery(query, thread_id=thread_id, user_id=user_id)
    guard = result.get("guard_result")
    payload = {
        "answer": result.get("answer", "") or "",
        "guard_decision": guard.decision if guard else "pass",
        "guard_message": guard.message if guard else None,
        "citations": result.get("citations", []) or [],
        "thread_id": thread_id,
    }
    _remember_turn(thread_id, user_id, query, payload)
    return payload


def _remember_turn(
    thread_id: str | None, user_id: str | None, query: str, payload: dict[str, Any]
) -> None:
    """把本轮问答写入会话记忆（Guard 拦截的拒答也记录，但由记忆层决定是否参与摘要）。"""
    if not thread_id:
        return
    try:
        from app.rag.memory import get_memory_service

        get_memory_service().append_turn(thread_id, user_id, query, payload.get("answer", ""))
    except Exception:
        pass
