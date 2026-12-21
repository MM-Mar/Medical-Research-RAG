from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path

from app.rag.parser.base import DocumentSource


class DocumentFetcher(ABC):
    """文档获取抽象 —— 对标 Java DocumentFetcher。"""

    @abstractmethod
    async def fetch(self, location: str, **kwargs) -> DocumentSource:
        ...


class LocalFileFetcher(DocumentFetcher):
    async def fetch(self, location: str, **kwargs) -> DocumentSource:
        path = Path(location)
        if not path.exists():
            raise FileNotFoundError(f"file not found: {location}")
        from app.rag.parser import detect_doc_type

        return DocumentSource(
            doc_name=path.name,
            path=str(path),
            doc_type=detect_doc_type(path.name),
        )


class HttpUrlFetcher(DocumentFetcher):
    async def fetch(self, location: str, **kwargs) -> DocumentSource:
        import httpx
        from app.rag.parser import detect_doc_type

        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            resp = await client.get(location)
            resp.raise_for_status()
        name = location.split("/")[-1].split("?")[0] or "download"
        return DocumentSource(
            doc_name=name,
            url=location,
            content=resp.content,
            doc_type=detect_doc_type(name),
        )


class FeishuFetcher(DocumentFetcher):
    """飞书文档获取 —— 需要外部飞书 SDK/API 凭证，未配置时抛错。"""

    async def fetch(self, location: str, **kwargs) -> DocumentSource:
        raise NotImplementedError("FeishuFetcher 需要配置飞书应用凭证后启用")
