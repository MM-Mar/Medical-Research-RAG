from __future__ import annotations
import io
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("pdf")
class PdfParser(DocumentParser):
    """PDF 解析器 —— 对标 Java TikaDocumentParser。

    文本用 pypdf 逐页提取；表格用 pdfplumber 抽取为 table block（best-effort）。
    """

    doc_type = "pdf"

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        raw = self._read_bytes(source)
        blocks: list[Block] = []
        texts: list[str] = []

        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))
            for page_no, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    texts.append(page_text)
                    blocks.append(Block(type="paragraph", text=page_text, page=page_no))
            pages = len(reader.pages)
        except Exception:
            pages = 0

        # 表格抽取（pdfplumber 缺失或失败不影响主流程）
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                for page_no, page in enumerate(pdf.pages, start=1):
                    for table in page.extract_tables() or []:
                        rows = [" | ".join((c or "").strip() for c in row) for row in table if row]
                        if rows:
                            blocks.append(
                                Block(type="table", text="\n".join(rows), page=page_no)
                            )
                    pages = pages or len(pdf.pages)
        except Exception:
            pass

        full_text = "\n\n".join(texts).strip()
        name = source.doc_name or (Path(source.path).name if source.path else "document.pdf")
        return ParsedDocument(
            doc_id=source.doc_id or name,
            doc_name=name,
            doc_type="pdf",
            blocks=blocks,
            full_text=full_text,
            metadata={"pages": pages, "chars": len(full_text)},
            parse_time_ms=(time.time() - t0) * 1000,
        )
