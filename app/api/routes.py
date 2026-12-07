from __future__ import annotations
from fastapi import APIRouter, HTTPException
from app.api.schemas import ChatRequest, ChatResponse, HealthResponse
from app.rag.service.graph import RAGService
from app.agent.multi_agent_graph import AgentService
from app.infra.logger import logger

router = APIRouter(prefix='/api/v1', tags=['chat'])

_rag_service: RAGService | None = None
_agent_service: AgentService | None = None


def _get_rag() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service


def _get_agent() -> AgentService:
    global _agent_service
    if _agent_service is None:
        _agent_service = AgentService()
    return _agent_service


@router.post('/chat', response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        if req.use_agent:
            result = _get_agent().query(req.query, thread_id=req.thread_id)
            answer = result.get('final_answer', '')
            citations = result.get('researcher_citations', [])
            guard_decision = result.get('guard_decision', 'pass')
            guard_message = result.get('guard_message')
        else:
            result = _get_rag().query(req.query, thread_id=req.thread_id, user_id=req.user_id)
            answer = result.get('answer', '')
            citations = result.get('citations', [])
            guard = result.get('guard_result')
            guard_decision = guard.decision if guard else 'pass'
            guard_message = guard.message if guard else None

        return ChatResponse(
            answer=answer,
            guard_decision=guard_decision,
            guard_message=guard_message,
            citations=citations,
            thread_id=req.thread_id,
        )
    except Exception as e:
        logger.error(f'chat endpoint error: {e}')
        raise HTTPException(status_code=500, detail=str(e))


@router.get('/health', response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        components={
            'rag_graph': 'ok',
            'agent_graph': 'ok',
            'normalizer': 'ok',
            'guard': 'ok',
        }
    )
