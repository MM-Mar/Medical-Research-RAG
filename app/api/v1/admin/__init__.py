from __future__ import annotations
from fastapi import APIRouter, Depends, HTTPException

from app.core.rate_limiter import TokenBucketRateLimiter
from app.infra.logger import logger
from app.system.audit import audit_log, get_audit_logs
from app.system.auth.deps import get_current_user, require_role

router = APIRouter(prefix="/admin", tags=["admin"])

AGENT_PROFILES = [
    {
        "profile_id": "default",
        "name": "医学研究助手",
        "description": "Coordinator → Researcher → Critic 三 Agent 协作",
        "max_iterations": 3,
    }
]


@router.get("/agent-profiles")
def list_agent_profiles() -> dict:
    return {"profiles": AGENT_PROFILES}


@router.get("/query-terms")
def list_query_terms() -> dict:
    import json
    from pathlib import Path

    path = Path("data/medical_terms.json")
    terms = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return {"total": len(terms), "terms": terms}


@router.get("/file-storage")
def list_files() -> dict:
    from pathlib import Path

    dir_path = Path("data/documents")
    files = [
        {"name": f.name, "size": f.stat().st_size}
        for f in sorted(dir_path.iterdir())
        if f.is_file()
    ] if dir_path.exists() else []
    return {"total": len(files), "files": files}


@router.get("/traces")
def list_traces(limit: int = 20) -> dict:
    """最近执行轨迹（本地 Trace 存储；LangSmith 开启时另有云端 trace）。"""
    from app.core.trace import tracing_status
    from app.rag.service.trace_hooks import list_traces as _list

    traces = _list(limit=limit)
    status = tracing_status()
    return {
        "traces": traces,
        "total": len(traces),
        "langsmith": status,
        "note": "" if status["enabled"] else "LangSmith 未启用（未配置 LANGSMITH_API_KEY），当前返回本地 Trace",
    }


@router.get("/audit-logs")
def list_audit_logs(_user=Depends(require_role("admin"))) -> dict:
    return {"logs": get_audit_logs()}


@router.get("/rate-limit/status")
async def rate_limit_status(user=Depends(get_current_user)) -> dict:
    limiter = TokenBucketRateLimiter(capacity=100, refill_rate=10.0)
    return {"user_id": user.user_id, "capacity": limiter.capacity, "refill_rate": limiter.refill_rate}


@router.post("/rate-limit/probe")
async def rate_limit_probe(user=Depends(get_current_user)) -> dict:
    limiter = TokenBucketRateLimiter(capacity=100, refill_rate=10.0)
    ok = await limiter.acquire(user.user_id)
    return {"allowed": ok, "user_id": user.user_id}
