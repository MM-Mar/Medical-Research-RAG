from __future__ import annotations

import pytest

from app.core.entities import RetrievedChunk
from app.rag.generation.generator import RAGGenerator


def _chunk(cid="1", text="帕金森病的典型症状是静止性震颤", doc_id="d1"):
    return RetrievedChunk(
        id=cid, text=text, score=0.9, source="vector", doc_name="parkinsons_overview", doc_id=doc_id
    )


class _FakeLLM:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = []

    def invoke_prompt(self, system, user, **kwargs):
        self.calls.append((system, user))
        if self.fail:
            raise RuntimeError("llm down")
        return "生成答案 [1]"

    async def ainvoke_prompt(self, system, user, **kwargs):
        return self.invoke_prompt(system, user, **kwargs)

    def invoke(self, messages):
        class _R:
            content = "图谱答案"

        return _R()

    async def astream(self, messages):
        for tok in ["生成", "答案"]:
            yield tok


def test_generate_with_chunks():
    gen = RAGGenerator()
    gen.llm = _FakeLLM()
    out = gen.generate("帕金森症状", [_chunk()])
    assert out == "生成答案 [1]"
    # 上下文走 ContextFormatter，内部 docId 已替换为 ref 编号
    user_prompt = gen.llm.calls[0][1]
    assert 'ref="1"' in user_prompt
    assert "data-ragent-doc-id" not in user_prompt


def test_generate_without_chunks_returns_no_evidence():
    gen = RAGGenerator()
    gen.llm = _FakeLLM()
    out = gen.generate("q", [])
    assert "暂未找到" in out or "建议" in out


def test_generate_llm_error_returns_message():
    gen = RAGGenerator()
    gen.llm = _FakeLLM(fail=True)
    out = gen.generate("q", [_chunk()])
    assert "生成失败" in out


@pytest.mark.asyncio
async def test_agenerate():
    gen = RAGGenerator()
    gen.llm = _FakeLLM()
    out = await gen.agenerate("q", [_chunk()])
    assert out == "生成答案 [1]"
    assert "暂未找到" in await gen.agenerate("q", [])


@pytest.mark.asyncio
async def test_stream():
    gen = RAGGenerator()
    gen.llm = _FakeLLM()
    tokens = [t async for t in gen.stream("q", [_chunk()])]
    assert tokens == ["生成", "答案"]


@pytest.mark.asyncio
async def test_stream_no_chunks():
    gen = RAGGenerator()
    gen.llm = _FakeLLM()
    tokens = [t async for t in gen.stream("q", [])]
    assert len(tokens) == 1


def test_format_context_legacy():
    gen = RAGGenerator()
    out = gen.format_context([_chunk()])
    assert "parkinsons_overview" in out
    assert "[1]" in out


def test_generate_graph_answer():
    gen = RAGGenerator()
    gen.llm = _FakeLLM()
    chunk = RetrievedChunk(
        id="g1", text="LRRK2 -> 帕金森", score=0.6, source="medical-graph",
        doc_name="graph:GENE_DISEASE", doc_id="g1", graph_path="GENE_DISEASE", pmids=["12345"],
    )
    assert gen.generate_graph_answer("q", [chunk]) == "图谱答案"
    assert "暂未找到" in gen.generate_graph_answer("q", [])
