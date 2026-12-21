from __future__ import annotations
from fastapi import APIRouter

from app.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    components = {
        "rag_graph": "ok",
        "agent_graph": "ok",
        "normalizer": "ok",
        "guard": "ok",
    }
    try:
        from app.infra.vectorstore import get_vectorstore

        components["vectorstore"] = f"ok ({get_vectorstore().count()} vectors)"
    except Exception as e:
        components["vectorstore"] = f"error: {e}"
    return HealthResponse(components=components)
