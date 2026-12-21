from __future__ import annotations
import csv
import io
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("csv")
class CsvParser(DocumentParser):
    """CSV 解析器 —— Python csv module，按行输出为 table block。"""

    doc_type = "csv"

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        raw = self._read_bytes(source)
        text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")
        rows: list[str] = []
        header: list[str] = []
        try:
            reader = csv.reader(io.StringIO(text))
            for i, row in enumerate(reader):
                if not any(c.strip() for c in row):
                    continue
                if i == 0:
                    header = [c.strip() for c in row]
                rows.append(" | ".join(c.strip() for c in row))
        except Exception:
            rows = [line for line in text.splitlines() if line.strip()]

        blocks = [Block(type="table", text="\n".join(rows))] if rows else []
        full_text = "\n".join(rows).strip()
        name = source.doc_name or (Path(source.path).name if source.path else "document.csv")
        return ParsedDocument(
            doc_id=source.doc_id or name,
            doc_name=name,
            doc_type="csv",
            blocks=blocks,
            full_text=full_text,
            metadata={"rows": len(rows), "columns": header},
            parse_time_ms=(time.time() - t0) * 1000,
        )
