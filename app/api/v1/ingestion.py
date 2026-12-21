from __future__ import annotations
from fastapi import APIRouter, HTTPException

from app.api.schemas import IngestionPipelineOut, IngestionTaskOut, IngestionTaskRequest
from app.rag.ingestion.pipeline_service import get_ingestion_service
from app.rag.parser.base import DocumentSource

router = APIRouter(prefix="/ingestion", tags=["ingestion"])


@router.get("/pipelines", response_model=list[IngestionPipelineOut])
def list_pipelines() -> list[IngestionPipelineOut]:
    return [IngestionPipelineOut(**p) for p in get_ingestion_service().list_pipelines()]


@router.post("/tasks", response_model=IngestionTaskOut)
def create_task(req: IngestionTaskRequest) -> IngestionTaskOut:
    sources: list[DocumentSource] = []
    if req.data_dir:
        from scripts.ingest_docs import collect_sources

        sources = collect_sources(req.data_dir)
    else:
        from app.rag.parser import detect_doc_type

        for path in req.paths:
            sources.append(
                DocumentSource(
                    doc_name=path.replace("\\", "/").split("/")[-1],
                    path=path,
                    doc_type=detect_doc_type(path),
                )
            )
    if not sources:
        raise HTTPException(status_code=400, detail="no documents to ingest")
    task = get_ingestion_service().create_task(sources)
    return IngestionTaskOut(**task)


@router.get("/tasks/{task_id}", response_model=IngestionTaskOut)
def get_task(task_id: str) -> IngestionTaskOut:
    task = get_ingestion_service().get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return IngestionTaskOut(**task)
