from __future__ import annotations

import pytest

from app.api.v1 import ingestion as ing_mod
from app.api.schemas import IngestionTaskRequest


def test_list_pipelines():
    pipelines = ing_mod.list_pipelines()
    assert pipelines and pipelines[0].pipeline_id == "default"


def test_create_task_no_documents():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        ing_mod.create_task(IngestionTaskRequest(paths=[]))
    assert exc.value.status_code == 400


def test_create_task_with_data_dir(monkeypatch):
    import app.rag.ingestion.pipeline_service as ps

    class _Svc:
        def create_task(self, sources):
            return {"task_id": "t1", "status": "running", "result": None}

        def get_task(self, task_id):
            return {"task_id": task_id, "status": "succeeded", "result": {"chunks": 1}}

    monkeypatch.setattr(ing_mod, "get_ingestion_service", lambda: _Svc())
    monkeypatch.setattr(
        "scripts.ingest_docs.collect_sources",
        lambda d: [object()],
    )
    task = ing_mod.create_task(IngestionTaskRequest(data_dir="data/documents"))
    assert task.task_id == "t1"
    assert ing_mod.get_task("t1").status == "succeeded"


def test_create_task_with_paths(monkeypatch):
    import app.rag.ingestion.pipeline_service as ps

    class _Svc:
        def __init__(self):
            self.sources = None

        def create_task(self, sources):
            self.sources = sources
            return {"task_id": "t2", "status": "running", "result": None}

        def get_task(self, task_id):
            return {"task_id": task_id, "status": "running", "result": None}

    svc = _Svc()
    monkeypatch.setattr(ing_mod, "get_ingestion_service", lambda: svc)
    task = ing_mod.create_task(IngestionTaskRequest(paths=["a.pdf", "b.md"]))
    assert task.task_id == "t2"
    assert [s.doc_type for s in svc.sources] == ["pdf", "markdown"]


def test_get_task_not_found(monkeypatch):
    from fastapi import HTTPException

    class _Svc:
        def get_task(self, task_id):
            return None

    monkeypatch.setattr(ing_mod, "get_ingestion_service", lambda: _Svc())
    with pytest.raises(HTTPException) as exc:
        ing_mod.get_task("nope")
    assert exc.value.status_code == 404
