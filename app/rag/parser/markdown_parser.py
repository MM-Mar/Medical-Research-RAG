from __future__ import annotations
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("markdown")
class MarkdownParser(DocumentParser):
    """Markdown 解析器 —— 按标题切分 heading/paragraph 块。"""

    doc_type = "markdown"

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        raw = self._read_bytes(source)
        text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")
        blocks: list[Block] = []
        current: list[str] = []
        current_heading = ""

        def _flush() -> None:
            body = "\n".join(current).strip()
            if body:
                blocks.append(
                    Block(type="paragraph", text=body, extra={"heading": current_heading})
                )
            current.clear()

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                _flush()
                level = len(stripped) - len(stripped.lstrip("#"))
                heading = stripped.lstrip("#").strip()
                current_heading = heading
                blocks.append(Block(type="heading", text=heading, extra={"level": level}))
            else:
                current.append(line)
        _flush()

        full_text = "\n\n".join(b.text for b in blocks if b.text).strip()
        name = source.doc_name or (Path(source.path).name if source.path else "document.md")
        return ParsedDocument(
            doc_id=source.doc_id or name,
            doc_name=name,
            doc_type="markdown",
            blocks=blocks,
            full_text=full_text,
            metadata={"blocks": len(blocks), "chars": len(full_text)},
            parse_time_ms=(time.time() - t0) * 1000,
        )
