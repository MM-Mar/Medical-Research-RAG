from __future__ import annotations
import time
from typing import Any

from app.rag.ingestion.pipeline import IngestionEngine
from app.rag.ingestion.nodes import (
    ChunkerNode,
    EnhancerNode,
    EnricherNode,
    IndexerNode,
    ParserNode,
)
from app.rag.parser.base import DocumentSource

DEFAULT_NODES = ["parser", "chunker", "enhancer", "enricher", "indexer"]


def build_default_engine() -> IngestionEngine:
    return IngestionEngine(
        nodes=[
            ParserNode(),
            ChunkerNode(),
            EnhancerNode(),
            EnricherNode(),
            IndexerNode(),
        ]
    )


class IngestionPipelineService:
    """入库管线 CRUD + 执行服务。"""

    def __init__(self) -> None:
        self._pipelines: dict[str, dict[str, Any]] = {
            "default": {
                "pipeline_id": "default",
                "name": "default-ingestion",
                "nodes": DEFAULT_NODES,
                "status": "active",
            }
        }
        self._tasks: dict[str, dict[str, Any]] = {}

    def list_pipelines(self) -> list[dict[str, Any]]:
        return list(self._pipelines.values())

    def get_pipeline(self, pipeline_id: str) -> dict[str, Any] | None:
        return self._pipelines.get(pipeline_id)

    def create_pipeline(self, name: str, nodes: list[str] | None = None) -> dict[str, Any]:
        import uuid

        pid = uuid.uuid4().hex
        pipeline = {
            "pipeline_id": pid,
            "name": name,
            "nodes": nodes or DEFAULT_NODES,
            "status": "active",
        }
        self._pipelines[pid] = pipeline
        return pipeline

    def delete_pipeline(self, pipeline_id: str) -> bool:
        if pipeline_id == "default":
            return False
        return self._pipelines.pop(pipeline_id, None) is not None

    async def run(self, sources: list[DocumentSource]) -> list[Any]:
        engine = build_default_engine()
        return await engine.run(sources)

    def create_task(self, sources: list[DocumentSource]) -> dict[str, Any]:
        import asyncio
        import threading
        import uuid

        task_id = uuid.uuid4().hex
        task: dict[str, Any] = {
            "task_id": task_id,
            "status": "running",
            "result": None,
            "created_at": time.time(),
            "total": len(sources),
            "completed": 0,
        }
        self._tasks[task_id] = task

        def _runner() -> None:
            try:
                results = asyncio.run(self.run(sources))
                task["result"] = [r if isinstance(r, dict) else vars(r) for r in results]
                task["status"] = "succeeded"
            except Exception as e:
                task["result"] = {"error": str(e)}
                task["status"] = "failed"
            finally:
                task["completed"] = task.get("total", 0)
                task["finished_at"] = time.time()

        threading.Thread(target=_runner, daemon=True).start()
        return task

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        return self._tasks.get(task_id)

    def list_tasks(self, limit: int = 50) -> list[dict[str, Any]]:
        tasks = list(self._tasks.values())
        tasks.sort(key=lambda t: t.get("created_at", 0), reverse=True)
        return tasks[:limit]


_service: IngestionPipelineService | None = None


def get_ingestion_service() -> IngestionPipelineService:
    global _service
    if _service is None:
        _service = IngestionPipelineService()
    return _service
