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

# 允许的实体类型（与 normalizer.ENTITY_TYPE_MAP 对齐，存原样英文标签）
VALID_ENTITY_TYPES = {"Disease", "Drug", "Gene", "Protein", "Symptom", "Biomarker", "Unknown"}


def _terms_path():
    from pathlib import Path

    return Path("data/medical_terms.json")


def _load_terms() -> list[dict]:
    import json

    path = _terms_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save_terms(terms: list[dict]) -> None:
    import json

    _terms_path().write_text(json.dumps(terms, ensure_ascii=False, indent=2), encoding="utf-8")


def _reload_normalizer() -> None:
    try:
        from app.rag.medical.normalizer import reload_normalizer

        reload_normalizer()
    except Exception as e:  # pragma: no cover
        logger.warning(f"normalizer reload skipped: {e}")


def _normalize_entity_type(value: str | None) -> str:
    raw = (value or "Unknown").strip()
    for t in VALID_ENTITY_TYPES:
        if t.lower() == raw.lower():
            return t
    return "Unknown"


@router.get("/agent-profiles")
def list_agent_profiles() -> dict:
    return {"profiles": AGENT_PROFILES}


@router.get("/query-terms")
def list_query_terms(keyword: str | None = None, entity_type: str | None = None) -> dict:
    terms = _load_terms()
    if keyword:
        kw = keyword.lower()
        terms = [
            t for t in terms
            if kw in str(t.get("alias", "")).lower()
            or kw in str(t.get("standard", "")).lower()
        ]
    if entity_type:
        terms = [t for t in terms if str(t.get("entity_type", "")).lower() == entity_type.lower()]
    return {"total": len(terms), "terms": terms}


@router.post("/query-terms")
def create_query_term(req: dict, _user=Depends(require_role("admin"))) -> dict:
    alias = str(req.get("alias") or "").strip()
    standard = str(req.get("standard") or "").strip()
    if not alias or not standard:
        raise HTTPException(status_code=400, detail="alias 和 standard 不能为空")
    terms = _load_terms()
    if any(str(t.get("alias", "")).lower() == alias.lower() for t in terms):
        raise HTTPException(status_code=409, detail=f"别名已存在: {alias}")
    term = {
        "alias": alias,
        "standard": standard,
        "entity_type": _normalize_entity_type(req.get("entity_type")),
    }
    terms.append(term)
    _save_terms(terms)
    _reload_normalizer()
    return {"term": term, "total": len(terms)}


@router.put("/query-terms/{index}")
def update_query_term(index: int, req: dict, _user=Depends(require_role("admin"))) -> dict:
    terms = _load_terms()
    if index < 0 or index >= len(terms):
        raise HTTPException(status_code=404, detail="term index out of range")
    alias = str(req.get("alias", terms[index].get("alias")) or "").strip()
    standard = str(req.get("standard", terms[index].get("standard")) or "").strip()
    if not alias or not standard:
        raise HTTPException(status_code=400, detail="alias 和 standard 不能为空")
    if any(
        i != index and str(t.get("alias", "")).lower() == alias.lower()
        for i, t in enumerate(terms)
    ):
        raise HTTPException(status_code=409, detail=f"别名已存在: {alias}")
    terms[index] = {
        "alias": alias,
        "standard": standard,
        "entity_type": _normalize_entity_type(req.get("entity_type", terms[index].get("entity_type"))),
    }
    _save_terms(terms)
    _reload_normalizer()
    return {"term": terms[index], "total": len(terms)}


@router.delete("/query-terms/{index}")
def delete_query_term(index: int, _user=Depends(require_role("admin"))) -> dict:
    terms = _load_terms()
    if index < 0 or index >= len(terms):
        raise HTTPException(status_code=404, detail="term index out of range")
    removed = terms.pop(index)
    _save_terms(terms)
    _reload_normalizer()
    return {"deleted": removed, "total": len(terms)}


@router.post("/query-terms/reload")
def reload_query_terms(_user=Depends(require_role("admin"))) -> dict:
    _reload_normalizer()
    return {"reloaded": True, "total": len(_load_terms())}


@router.get("/file-storage")
def list_files() -> dict:
    from pathlib import Path

    dir_path = Path("data/documents")
    files = [
        {"name": f.name, "size": f.stat().st_size, "modified_at": f.stat().st_mtime}
        for f in sorted(dir_path.iterdir())
        if f.is_file()
    ] if dir_path.exists() else []
    return {"total": len(files), "files": files}


@router.get("/knowledge/documents")
def list_knowledge_documents(keyword: str | None = None) -> dict:
    """知识库文档列表：来自 data/documents + 向量库中按 doc_name 聚合的 chunk 数。"""
    from pathlib import Path

    dir_path = Path("data/documents")
    chunk_counts: dict[str, int] = {}
    try:
        from app.infra.vectorstore import get_vectorstore

        coll = get_vectorstore().get_or_create_collection()
        data = coll.get(include=["metadatas"])
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            name = str(meta.get("doc_name") or "")
            if name:
                chunk_counts[name] = chunk_counts.get(name, 0) + 1
    except Exception as e:
        logger.debug(f"knowledge chunk stats skipped: {e}")

    docs = []
    if dir_path.exists():
        for f in sorted(dir_path.iterdir()):
            if not f.is_file():
                continue
            base = f.name.rsplit(".", 1)[0]
            docs.append(
                {
                    "name": f.name,
                    "size": f.stat().st_size,
                    "modified_at": f.stat().st_mtime,
                    "chunks": chunk_counts.get(base, chunk_counts.get(f.name, 0)),
                }
            )
    if keyword:
        kw = keyword.lower()
        docs = [d for d in docs if kw in d["name"].lower()]
    return {"total": len(docs), "documents": docs}


@router.delete("/knowledge/documents/{name}")
def delete_knowledge_document(name: str, _user=Depends(require_role("admin"))) -> dict:
    """删除知识库文档：删本地文件 + 向量库中该文档的 chunks。"""
    from pathlib import Path

    safe_name = Path(name).name
    if safe_name != name or not safe_name:
        raise HTTPException(status_code=400, detail="非法文件名")
    file_path = Path("data/documents") / safe_name
    removed_file = False
    if file_path.exists() and file_path.is_file():
        file_path.unlink()
        removed_file = True
    removed_chunks = 0
    try:
        from app.infra.vectorstore import get_vectorstore

        coll = get_vectorstore().get_or_create_collection()
        base = safe_name.rsplit(".", 1)[0]
        data = coll.get(include=["metadatas"])
        ids = [
            cid
            for cid, meta in zip(data.get("ids") or [], data.get("metadatas") or [])
            if meta and str(meta.get("doc_name") or "") in (base, safe_name)
        ]
        if ids:
            coll.delete(ids=ids)
            removed_chunks = len(ids)
    except Exception as e:
        logger.warning(f"delete chunks failed: {e}")
    if not removed_file and removed_chunks == 0:
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": safe_name, "file_removed": removed_file, "chunks_removed": removed_chunks}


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


@router.get("/traces/{run_id}")
def get_trace_detail(run_id: str) -> dict:
    from app.rag.service.trace_hooks import get_trace as _get

    trace = _get(run_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="trace not found")
    return trace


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


@router.get("/intent-tree")
def list_intent_tree(_user=Depends(require_role("admin"))) -> dict:
    """意图树全量节点列表（含未启用的），管理台展示用。"""
    from app.rag.intent.tree_classifier import IntentTreeManager

    return {"nodes": IntentTreeManager.get().list_nodes()}


@router.post("/intent-tree/reload")
def reload_intent_tree(_user=Depends(require_role("admin"))) -> dict:
    """清空意图树缓存，下次请求回源重建（对标 Java clearIntentTreeCache）。"""
    from app.rag.intent.tree_classifier import IntentTreeManager

    IntentTreeManager.get().reload()
    return {"reloaded": True}


@router.get("/queue/status")
async def queue_status(_user=Depends(require_role("admin"))) -> dict:
    """分布式排队限流当前状态（Redis 可用时返回在跑/排队数）。"""
    from app.core.fair_queue_limiter import get_fair_queue_limiter

    return await get_fair_queue_limiter().status()
