from __future__ import annotations
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("mineru")
class MinerUParser(DocumentParser):
    """MinerU 论文解析器 —— 远程服务调用 + 轮询等待（对标 Java MinerUPollingExecutor）。

    远程不可用时降级到本地 PdfParser。
    """

    doc_type = "pdf"

    def __init__(self, endpoint: str | None = None, api_key: str | None = None, timeout: int = 60) -> None:
        from app.config import settings

        self.endpoint = (endpoint or settings.mineru.mineru_endpoint).rstrip("/")
        self.api_key = api_key or settings.mineru.mineru_api_key
        self.timeout = timeout

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        try:
            import httpx

            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            raw = self._read_bytes(source)
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.post(
                    f"{self.endpoint}/parse",
                    files={"file": (source.doc_name or "paper.pdf", raw, "application/pdf")},
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
            task_id = data.get("task_id") or data.get("id")
            if task_id:
                status = await self._poll(client, task_id, headers)
                if status.get("markdown") or status.get("text"):
                    text = status.get("markdown") or status.get("text") or ""
                    blocks = [Block(type="paragraph", text=p) for p in text.split("\n\n") if p.strip()]
                    return ParsedDocument(
                        doc_id=source.doc_id or source.doc_name,
                        doc_name=source.doc_name,
                        doc_type="pdf",
                        blocks=blocks,
                        full_text=text,
                        metadata={"parser": "mineru", "task_id": task_id},
                        parse_time_ms=(time.time() - t0) * 1000,
                    )
        except Exception:
            pass

        from app.rag.parser.pdf_parser import PdfParser

        doc = await PdfParser().parse(source)
        doc.metadata["parser"] = "pdf-fallback"
        return doc

    async def _poll(self, client, task_id: str, headers: dict, interval: float = 1.0) -> dict:
        import asyncio

        elapsed = 0.0
        while elapsed < self.timeout:
            resp = await client.get(f"{self.endpoint}/parse/{task_id}", headers=headers)
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") in ("done", "completed", "success"):
                return data
            if data.get("status") in ("failed", "error"):
                return {}
            await asyncio.sleep(interval)
            elapsed += interval
        return {}
