from __future__ import annotations

import pytest

from app.rag.ingestion.pipeline_service import IngestionPipelineService, get_ingestion_service
from app.rag.parser.base import DocumentSource


def test_pipeline_crud():
    svc = IngestionPipelineService()
    assert len(svc.list_pipelines()) == 1
    p = svc.create_pipeline("custom")
    assert svc.get_pipeline(p["pipeline_id"]) is not None
    assert svc.get_pipeline("nope") is None


def test_get_ingestion_service_singleton():
    assert get_ingestion_service() is get_ingestion_service()


@pytest.mark.asyncio
async def test_pipeline_service_run(tmp_path, monkeypatch):
    p = tmp_path / "doc.txt"
    p.write_text("帕金森病症状", encoding="utf-8")

    class _FakeVS:
        def upsert(self, ids, texts, metadatas=None, embeddings=None):
            pass

    import app.infra.vectorstore as vs_module

    monkeypatch.setattr(vs_module, "get_vectorstore", lambda: _FakeVS())
    svc = IngestionPipelineService()
    results = await svc.run([DocumentSource(doc_name=p.name, path=str(p), doc_type="text")])
    assert results[0].status == "succeeded"


def test_pipeline_create_task_and_poll(tmp_path, monkeypatch):
    import time

    p = tmp_path / "doc.txt"
    p.write_text("左旋多巴机制", encoding="utf-8")

    class _FakeVS:
        def upsert(self, ids, texts, metadatas=None, embeddings=None):
            pass

    import app.infra.vectorstore as vs_module

    monkeypatch.setattr(vs_module, "get_vectorstore", lambda: _FakeVS())
    svc = IngestionPipelineService()
    task = svc.create_task([DocumentSource(doc_name=p.name, path=str(p), doc_type="text")])
    tid = task["task_id"]
    for _ in range(50):
        current = svc.get_task(tid)
        if current["status"] != "running":
            break
        time.sleep(0.05)
    assert svc.get_task(tid)["status"] == "succeeded"
    assert svc.get_task("nope") is None
