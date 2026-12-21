from __future__ import annotations
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("text")
class TextParser(DocumentParser):
    """纯文本解析器 —— .txt / 未知类型兜底。"""

    doc_type = "text"

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        raw = self._read_bytes(source)
        text = raw.decode("utf-8", errors="replace").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        blocks = [Block(type="paragraph", text=p) for p in paragraphs] or (
            [Block(type="paragraph", text=text)] if text.strip() else []
        )
        name = source.doc_name or (Path(source.path).name if source.path else "text")
        return ParsedDocument(
            doc_id=source.doc_id or name,
            doc_name=name,
            doc_type="text",
            blocks=blocks,
            full_text=text,
            metadata={"chars": len(text)},
            parse_time_ms=(time.time() - t0) * 1000,
        )
