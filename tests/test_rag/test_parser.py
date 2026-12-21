from __future__ import annotations
import io

import pytest

from app.rag.parser import ParserRegistry, detect_doc_type
from app.rag.parser.base import DocumentSource


@pytest.mark.asyncio
async def test_text_parser(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("第一段内容。\n\n第二段内容。", encoding="utf-8")
    doc = await ParserRegistry.get("text").parse(DocumentSource(doc_name=p.name, path=str(p)))
    assert doc.doc_type == "text"
    assert len(doc.blocks) == 2
    assert "第一段内容" in doc.full_text


@pytest.mark.asyncio
async def test_markdown_parser(tmp_path):
    p = tmp_path / "doc.md"
    p.write_text("# 标题一\n\n正文内容。\n\n## 标题二\n\n更多内容。", encoding="utf-8")
    doc = await ParserRegistry.get("markdown").parse(DocumentSource(doc_name=p.name, path=str(p)))
    types = [b.type for b in doc.blocks]
    assert "heading" in types
    assert "正文内容" in doc.full_text


@pytest.mark.asyncio
async def test_csv_parser(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("name,age\nAlice,30\nBob,25\n", encoding="utf-8")
    doc = await ParserRegistry.get("csv").parse(DocumentSource(doc_name=p.name, path=str(p)))
    assert doc.doc_type == "csv"
    assert "Alice" in doc.full_text
    assert doc.metadata["rows"] == 3


@pytest.mark.asyncio
async def test_excel_parser(tmp_path):
    import openpyxl

    p = tmp_path / "sheet.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "药物"
    ws.append(["药物", "机制"])
    ws.append(["左旋多巴", "多巴胺前体"])
    wb.save(p)

    doc = await ParserRegistry.get("excel").parse(DocumentSource(doc_name=p.name, path=str(p)))
    assert doc.doc_type == "excel"
    assert "左旋多巴" in doc.full_text
    assert "药物" in doc.metadata["sheets"]


@pytest.mark.asyncio
async def test_docx_parser(tmp_path):
    import docx

    p = tmp_path / "report.docx"
    d = docx.Document()
    d.add_heading("研究报告", level=1)
    d.add_paragraph("帕金森病研究摘要。")
    d.save(p)

    doc = await ParserRegistry.get("docx").parse(DocumentSource(doc_name=p.name, path=str(p)))
    assert doc.doc_type == "docx"
    assert "帕金森病研究摘要" in doc.full_text
    assert any(b.type == "heading" for b in doc.blocks)


@pytest.mark.asyncio
async def test_pdf_parser(tmp_path):
    from pypdf import PdfWriter

    # 生成一个最小 PDF（无文本也可解析，验证不报错 + 结构正确）
    p = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(p, "wb") as f:
        writer.write(f)

    doc = await ParserRegistry.get("pdf").parse(DocumentSource(doc_name=p.name, path=str(p)))
    assert doc.doc_type == "pdf"
    assert doc.metadata["pages"] == 1


@pytest.mark.asyncio
async def test_image_parser(tmp_path):
    from PIL import Image

    p = tmp_path / "img.png"
    Image.new("RGB", (32, 32), color="white").save(p)

    doc = await ParserRegistry.get("image").parse(DocumentSource(doc_name=p.name, path=str(p)))
    assert doc.doc_type == "image"
    assert "ocr_available" in doc.metadata


def test_detect_doc_type():
    assert detect_doc_type("a.pdf") == "pdf"
    assert detect_doc_type("a.XLSX") == "excel"
    assert detect_doc_type("a.unknown") == "unknown"
    assert "pdf" in ParserRegistry.supported()
