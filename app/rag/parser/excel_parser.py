from __future__ import annotations
import io
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("excel")
class ExcelParser(DocumentParser):
    """Excel 解析器 —— openpyxl，每个 sheet 转为文本块；支持单元格超链接提取。"""

    doc_type = "excel"

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        raw = self._read_bytes(source)
        blocks: list[Block] = []
        texts: list[str] = []
        sheet_names: list[str] = []
        try:
            import openpyxl

            wb = openpyxl.load_workbook(io.BytesIO(raw), data_only=True)
            for ws in wb.worksheets:
                sheet_names.append(ws.title)
                rows = []
                for row in ws.iter_rows():
                    values = []
                    for cell in row:
                        value = "" if cell.value is None else str(cell.value).strip()
                        if cell.hyperlink and cell.hyperlink.target:
                            value = f"{value} ({cell.hyperlink.target})" if value else cell.hyperlink.target
                        values.append(value)
                    if any(values):
                        rows.append(" | ".join(values))
                if rows:
                    table_text = f"[Sheet: {ws.title}]\n" + "\n".join(rows)
                    blocks.append(Block(type="table", text=table_text, extra={"sheet": ws.title}))
                    texts.append(table_text)
        except Exception:
            pass

        full_text = "\n\n".join(texts).strip()
        name = source.doc_name or (Path(source.path).name if source.path else "document.xlsx")
        return ParsedDocument(
            doc_id=source.doc_id or name,
            doc_name=name,
            doc_type="excel",
            blocks=blocks,
            full_text=full_text,
            metadata={"sheets": sheet_names, "chars": len(full_text)},
            parse_time_ms=(time.time() - t0) * 1000,
        )
