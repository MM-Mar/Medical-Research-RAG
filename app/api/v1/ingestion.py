from __future__ import annotations
import threading
from typing import Any
from uuid import uuid4
from fastapi import APIRouter, HTTPException

from app.api.schemas import IngestionPipelineOut, IngestionTaskOut, IngestionTaskRequest
from app.infra.logger import logger

router = APIRouter(prefix="/ingestion", tags=["ingestion"])

_PIPELINES: dict[str, dict[str, Any]] = {
    "default": {
        "pipeline_id": "default",
        "name": "default-ingestion",
        "nodes": ["fetcher", "parser", "chunker", "enhancer", "enricher", "indexer"],
        "status": "active",
    }
}
_TASKS: dict[str, dict[str, Any]] = {}


@router.get("/pipelines", response_model=list[IngestionPipelineOut])
def list_pipelines() -> list[IngestionPipelineOut]:
    return [IngestionPipelineOut(**p) for p in _PIPELINES.values()]


@router.post("/tasks", response_model=IngestionTaskOut)
def create_task(req: IngestionTaskRequest) -> IngestionTaskOut:
    task_id = uuid4().hex
    task: dict[str, Any] = {"task_id": task_id, "status": "running", "result": None}
    _TASKS[task_id] = task

    def _run() -> None:
        try:
            from scripts.index_documents import build_index

            result = build_index(req.data_dir or "data/documents")
            task["result"] = result
            task["status"] = "succeeded"
        except Exception as e:
            logger.error(f"ingestion task {task_id} failed: {e}")
            task["result"] = {"error": str(e)}
            task["status"] = "failed"

    threading.Thread(target=_run, daemon=True).start()
    return IngestionTaskOut(**task)


@router.get("/tasks/{task_id}", response_model=IngestionTaskOut)
def get_task(task_id: str) -> IngestionTaskOut:
    task = _TASKS.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return IngestionTaskOut(**task)
