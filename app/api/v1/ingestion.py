from __future__ import annotations
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.api.schemas import IngestionPipelineOut, IngestionTaskOut, IngestionTaskRequest
from app.rag.ingestion.pipeline_service import get_ingestion_service
from app.rag.parser.base import DocumentSource

router = APIRouter(prefix="/ingestion", tags=["ingestion"])

UPLOAD_DIR = Path("data/documents")
ALLOWED_UPLOAD_SUFFIXES = {".txt", ".md", ".pdf", ".docx", ".csv", ".xlsx", ".xls", ".png", ".jpg", ".jpeg"}


@router.get("/pipelines", response_model=list[IngestionPipelineOut])
def list_pipelines() -> list[IngestionPipelineOut]:
    return [IngestionPipelineOut(**p) for p in get_ingestion_service().list_pipelines()]


@router.post("/pipelines", response_model=IngestionPipelineOut)
def create_pipeline(req: dict) -> IngestionPipelineOut:
    name = str(req.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="pipeline name required")
    nodes = req.get("nodes") or None
    if nodes is not None and not isinstance(nodes, list):
        raise HTTPException(status_code=400, detail="nodes must be a list")
    pipeline = get_ingestion_service().create_pipeline(name, [str(n) for n in nodes] if nodes else None)
    return IngestionPipelineOut(**pipeline)


@router.delete("/pipelines/{pipeline_id}")
def delete_pipeline(pipeline_id: str) -> dict:
    if not get_ingestion_service().delete_pipeline(pipeline_id):
        raise HTTPException(status_code=404, detail="pipeline not found or builtin")
    return {"deleted": pipeline_id}


@router.get("/tasks")
def list_tasks(limit: int = 50) -> dict:
    tasks = get_ingestion_service().list_tasks(limit=limit)
    return {"total": len(tasks), "tasks": tasks}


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


@router.post("/upload")
async def upload_and_ingest(file: UploadFile = File(...)) -> dict:
    """上传文档到 data/documents 并立即创建入库任务（供前端管理后台使用）。"""
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {suffix}")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOAD_DIR / filename
    if target.exists():
        target = UPLOAD_DIR / f"{Path(filename).stem}_{uuid4().hex[:6]}{suffix}"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="文件内容为空")
    target.write_bytes(content)

    from app.rag.parser import detect_doc_type

    source = DocumentSource(doc_name=target.name, path=str(target), doc_type=detect_doc_type(target.name))
    task = get_ingestion_service().create_task([source])
    return {"file": target.name, "size": len(content), "task": IngestionTaskOut(**task).model_dump()}


@router.get("/tasks/{task_id}", response_model=IngestionTaskOut)
def get_task(task_id: str) -> IngestionTaskOut:
    task = get_ingestion_service().get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return IngestionTaskOut(**task)
