from __future__ import annotations
from pathlib import Path
from fastapi import APIRouter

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

    path = Path("data/medical_terms.json")
    terms = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    return {"total": len(terms), "terms": terms}


@router.get("/file-storage")
def list_files() -> dict:
    dir_path = Path("data/documents")
    files = [
        {"name": f.name, "size": f.stat().st_size}
        for f in sorted(dir_path.iterdir())
        if f.is_file()
    ] if dir_path.exists() else []
    return {"total": len(files), "files": files}


@router.get("/traces")
def list_traces() -> dict:
    return {"traces": [], "note": "LangSmith 集成需配置 LANGSMITH_API_KEY"}
