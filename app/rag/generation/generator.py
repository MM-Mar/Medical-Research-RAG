from __future__ import annotations
from typing import Any, AsyncIterator

from app.core.entities import RetrievedChunk
from app.infra.llm import get_llm
from app.infra.logger import logger
from app.rag.prompt import get_context_formatter, get_prompt_loader
from app.rag.prompt.templates import (
    CHUNK_FORMAT,
    GRAPH_QUESTION_PROMPT,
    NO_EVIDENCE_PROMPT,
    RAG_ANSWER_PROMPT,
    SYSTEM_PROMPT,
)
from app.rag.source import CitationContextEnricher, SourcesAssembler

# 生成提示词默认走模板加载器，失败时退回内置常量（保持离线可用）
SYSTEM_PATH = "system_rag"
ANSWER_PATH = "rag_answer"


def _system_prompt() -> str:
    try:
        return get_prompt_loader().load(SYSTEM_PATH)
    except Exception:
        return SYSTEM_PROMPT


def _answer_prompt(question: str, context: str, history: str) -> str:
    try:
        return get_prompt_loader().render(
            ANSWER_PATH, {"question": question, "context": context, "history": history}
        )
    except Exception:
        return RAG_ANSWER_PROMPT.format(question=question, context=context, history=history)


class RAGGenerator:
    """RAG 答案生成器 —— 对标 Java RAGPromptService + GenerationService。

    上下文通过 ContextFormatter 输出带 data-ragent-doc-id 锚点，再经 CitationContextEnricher
    注入 ref 编号；内部 docId 不会暴露给模型。
    """

    def __init__(self) -> None:
        self.llm = get_llm()
        self._formatter = get_context_formatter()
        self._enricher = CitationContextEnricher()

    # 兼容旧调用：保留纯文本格式化
    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        lines = []
        for i, c in enumerate(chunks, start=1):
            pmids_str = ", ".join(c.pmids[:5]) if c.pmids else "N/A"
            source_label = "图谱" if "graph" in c.source else "文档"
            lines.append(
                CHUNK_FORMAT.format(
                    index=i,
                    source=source_label,
                    text=c.text[:300],
                    doc_name=c.doc_name,
                    pmids=pmids_str,
                )
            )
        return "\n\n".join(lines)

    def _build_context(self, chunks: list[RetrievedChunk], context_top_k: int = 10) -> str:
        kb_context = self._formatter.format_kb_context(chunks, context_top_k=context_top_k)
        sources = SourcesAssembler().assemble(chunks)
        return self._enricher.enrich(kb_context, sources)

    def _prepare(self, question: str, chunks: list[RetrievedChunk], history: str = "") -> str:
        context = self._build_context(chunks)
        return _answer_prompt(question, context, history or "无")

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: str = "",
    ) -> str:
        if not chunks:
            return NO_EVIDENCE_PROMPT
        try:
            return self.llm.invoke_prompt(system=_system_prompt(), user=self._prepare(question, chunks, history))
        except Exception as e:
            logger.error(f"RAG generation failed: {e}")
            return f"生成失败: {e}"

    async def agenerate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: str = "",
    ) -> str:
        if not chunks:
            return NO_EVIDENCE_PROMPT
        return await self.llm.ainvoke_prompt(
            system=_system_prompt(), user=self._prepare(question, chunks, history)
        )

    def stream(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: str = "",
    ) -> AsyncIterator[str]:
        async def _gen() -> AsyncIterator[str]:
            if not chunks:
                yield NO_EVIDENCE_PROMPT
                return
            from langchain_core.messages import HumanMessage, SystemMessage

            messages = [
                SystemMessage(content=_system_prompt()),
                HumanMessage(content=self._prepare(question, chunks, history)),
            ]
            async for token in self.llm.astream(messages):
                if token:
                    yield token

        return _gen()

    def generate_graph_answer(self, question: str, graph_chunks: list[RetrievedChunk]) -> str:
        """图谱专用问答 —— 对标 Java GRAPH_QUESTION_PROMPT。"""
        if not graph_chunks:
            return NO_EVIDENCE_PROMPT
        graph_context = self._formatter.format_graph_context(graph_chunks)
        pmids = sorted({p for c in graph_chunks for p in (c.pmids or [])})
        from langchain_core.messages import HumanMessage, SystemMessage

        prompt = GRAPH_QUESTION_PROMPT.format(
            question=question, graph_context=graph_context, pmids=", ".join(pmids) or "N/A"
        )
        return self.llm.invoke([SystemMessage(content=_system_prompt()), HumanMessage(content=prompt)]).content or ""
