from __future__ import annotations

import pytest

from app.core.entities import RetrievedChunk
from app.rag.prompt import (
    ContextFormatter,
    PromptTemplateLoader,
    cleanup_prompt,
    fill_slots,
    parse_sections,
)
from app.rag.retriever import (
    Deduplicator,
    MedicalAnswerGuardPost,
    RetrievalBudget,
    RerankPostprocessor,
    evidence_gate,
)


def _chunk(cid, text, doc_id="d1", source="vector"):
    return RetrievedChunk(
        id=cid, text=text, score=0.5, source=source, doc_name="doc", doc_id=doc_id
    )


# ---------- prompt ----------

def test_fill_slots_and_cleanup():
    assert fill_slots("a={a} b={b}", {"a": 1}) == "a=1 b={b}"
    assert cleanup_prompt("x\n\n\n\ny") == "x\n\ny"


def test_parse_sections():
    content = "--- section: one ---\nA\n--- section: two ---\nB"
    assert parse_sections(content) == {"one": "A", "two": "B"}


def test_loader_builtin_and_file(tmp_path):
    (tmp_path / "custom.md").write_text("你好 {name}", encoding="utf-8")
    loader = PromptTemplateLoader(base_dir=str(tmp_path))
    assert "神经退行性疾病" in loader.load("system_rag")
    assert loader.render("custom", {"name": "世界"}) == "你好 世界"
    with pytest.raises(FileNotFoundError):
        loader.load("not-exists")


def test_context_formatter_groups_by_doc():
    fmt = ContextFormatter()
    out = fmt.format_kb_context([_chunk("1", "A"), _chunk("2", "B")])
    assert out.count("data-ragent-doc-id") == 1  # 同 doc_id 合并
    assert "A" in out and "B" in out


def test_context_formatter_top_k():
    fmt = ContextFormatter()
    chunks = [_chunk(str(i), f"t{i}", doc_id=f"d{i}") for i in range(5)]
    out = fmt.format_kb_context(chunks, context_top_k=2)
    assert out.count("data-ragent-doc-id") == 2


# ---------- retriever ----------

def test_guard_post_blocks_no_citation():
    decision, msg = MedicalAnswerGuardPost().check("无引用答案", [])
    assert decision == "no_evidence" and msg


def test_guard_post_blocks_high_risk_without_hedge():
    decision, _ = MedicalAnswerGuardPost().check("剂量为 100mg [1]", [{"i": 1}])
    assert decision == "high_risk"


def test_guard_post_passes_with_hedge():
    decision, _ = MedicalAnswerGuardPost().check("剂量可能为 100mg，建议咨询医生 [1]", [{"i": 1}])
    assert decision == "pass"


def test_guard_post_blocks_empty():
    assert MedicalAnswerGuardPost().check("", [])[0] == "no_evidence"


def test_dedup_similar_chunks():
    d = Deduplicator(threshold=0.5)
    chunks = [_chunk("1", "帕金森病的主要症状包括震颤"), _chunk("2", "帕金森病的主要症状包括震颤"), _chunk("3", "完全不同的内容")]
    out = d.dedup(chunks)
    assert len(out) == 2


def test_budget_dict_roundtrip():
    b = RetrievalBudget(recall_budget=3, context_top_k=4)
    assert RetrievalBudget.from_dict(b.to_dict()).recall_budget == 3


def test_rerank_postprocessor_fallback():
    p = RerankPostprocessor()

    class _Broken:
        def rerank(self, *a, **k):
            raise RuntimeError("boom")

    p._reranker = _Broken()
    out = p.rerank("q", [_chunk("1", "a"), _chunk("2", "b")], top_n=1)
    assert len(out) == 1


def test_evidence_gate():
    assert evidence_gate([]) is False
    assert evidence_gate([_chunk("1", "x")]) is True
