from __future__ import annotations

import pytest

from app.rag.parser.base import DocumentSource
from app.rag.parser.mineru_parser import MinerUParser


@pytest.mark.asyncio
async def test_mineru_falls_back_to_pdf(tmp_path, monkeypatch):
    from pypdf import PdfWriter

    p = tmp_path / "paper.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(p, "wb") as f:
        writer.write(f)

    parser = MinerUParser(endpoint="http://127.0.0.1:1", timeout=0.2)
    doc = await parser.parse(DocumentSource(doc_name=p.name, path=str(p), doc_type="pdf"))
    assert doc.doc_type == "pdf"
    assert doc.metadata.get("parser") == "pdf-fallback"


@pytest.mark.asyncio
async def test_mineru_remote_success(monkeypatch):
    class _Resp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, **kwargs):
            return _Resp({"task_id": "t1"})

        async def get(self, url, **kwargs):
            return _Resp({"status": "done", "markdown": "论文正文\n\n第二段"})

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    parser = MinerUParser(endpoint="http://mineru.local", timeout=1)
    doc = await parser.parse(DocumentSource(doc_name="p.pdf", content=b"%PDF", doc_type="pdf"))
    assert doc.metadata.get("parser") == "mineru"
    assert "论文正文" in doc.full_text


@pytest.mark.asyncio
async def test_mineru_poll_failed(monkeypatch):
    class _Resp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, **kwargs):
            return _Resp({"task_id": "t2"})

        async def get(self, url, **kwargs):
            return _Resp({"status": "failed"})

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    parser = MinerUParser(endpoint="http://mineru.local", timeout=1)
    doc = await parser.parse(DocumentSource(doc_name="p.pdf", content=b"%PDF", doc_type="pdf"))
    assert doc.metadata.get("parser") == "pdf-fallback"
