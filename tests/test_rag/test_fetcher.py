from __future__ import annotations

import pytest

from app.rag.ingestion.nodes.fetcher import LocalFileFetcher, HttpUrlFetcher, FeishuFetcher


@pytest.mark.asyncio
async def test_local_file_fetcher(tmp_path):
    p = tmp_path / "note.md"
    p.write_text("# hi", encoding="utf-8")
    source = await LocalFileFetcher().fetch(str(p))
    assert source.doc_name == "note.md"
    assert source.doc_type == "markdown"
    assert source.path == str(p)


@pytest.mark.asyncio
async def test_local_file_fetcher_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        await LocalFileFetcher().fetch(str(tmp_path / "nope.txt"))


@pytest.mark.asyncio
async def test_feishu_fetcher_not_implemented():
    with pytest.raises(NotImplementedError):
        await FeishuFetcher().fetch("https://feishu.cn/docx/xxx")


@pytest.mark.asyncio
async def test_http_url_fetcher(monkeypatch):
    class _Resp:
        content = b"hello world"

        def raise_for_status(self):
            pass

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            return _Resp()

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    source = await HttpUrlFetcher().fetch("https://example.com/files/a.txt?x=1")
    assert source.doc_name == "a.txt"
    assert source.content == b"hello world"
    assert source.doc_type == "text"
