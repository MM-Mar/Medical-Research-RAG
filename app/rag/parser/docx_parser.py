from __future__ import annotations
import io
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("docx")
class DocxParser(DocumentParser):
    """Word 解析器 —— python-docx，段落 + 表格。"""

    doc_type = "docx"

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        raw = self._read_bytes(source)
        blocks: list[Block] = []
        texts: list[str] = []
        try:
            import docx

            document = docx.Document(io.BytesIO(raw))
            for para in document.paragraphs:
                text = (para.text or "").strip()
                if not text:
                    continue
                style = (para.style.name or "").lower()
                block_type = "heading" if "heading" in style or "标题" in style else "paragraph"
                blocks.append(Block(type=block_type, text=text))
                texts.append(text)
            for table in document.tables:
                rows = [
                    " | ".join((cell.text or "").strip() for cell in row.cells)
                    for row in table.rows
                ]
                table_text = "\n".join(rows)
                if table_text.strip():
                    blocks.append(Block(type="table", text=table_text))
                    texts.append(table_text)
        except Exception:
            pass

        full_text = "\n\n".join(texts).strip()
        name = source.doc_name or (Path(source.path).name if source.path else "document.docx")
        return ParsedDocument(
            doc_id=source.doc_id or name,
            doc_name=name,
            doc_type="docx",
            blocks=blocks,
            full_text=full_text,
            metadata={"chars": len(full_text)},
            parse_time_ms=(time.time() - t0) * 1000,
        )
