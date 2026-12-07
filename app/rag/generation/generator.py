from __future__ import annotations
from typing import Any, AsyncIterator
from app.core.entities import RetrievedChunk
from app.infra.llm import get_llm
from app.infra.logger import logger
from app.rag.prompt.templates import (
    SYSTEM_PROMPT, RAG_ANSWER_PROMPT, GRAPH_QUESTION_PROMPT, NO_EVIDENCE_PROMPT, CHUNK_FORMAT,
)


class RAGGenerator:
    """RAG 答案生成器 —— 对标 Java RAGPromptService + GenerationService"""

    def __init__(self) -> None:
        self.llm = get_llm()

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        lines = []
        for i, c in enumerate(chunks, start=1):
            pmids_str = ', '.join(c.pmids[:5]) if c.pmids else 'N/A'
            source_label = '图谱' if 'graph' in c.source else '文档'
            lines.append(CHUNK_FORMAT.format(
                index=i, source=source_label, text=c.text[:300],
                doc_name=c.doc_name, pmids=pmids_str,
            ))
        return '\n\n'.join(lines)

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: str = '',
    ) -> str:
        if not chunks:
            return NO_EVIDENCE_PROMPT

        context = self.format_context(chunks)
        prompt = RAG_ANSWER_PROMPT.format(question=question, context=context, history=history or '无')
        try:
            return self.llm.invoke_prompt(system=SYSTEM_PROMPT, user=prompt)
        except Exception as e:
            logger.error(f'RAG generation failed: {e}')
            return f'生成失败: {e}'

    async def agenerate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: str = '',
    ) -> str:
        if not chunks:
            return NO_EVIDENCE_PROMPT
        context = self.format_context(chunks)
        prompt = RAG_ANSWER_PROMPT.format(question=question, context=context, history=history or '无')
        return await self.llm.ainvoke_prompt(system=SYSTEM_PROMPT, user=prompt)

    def stream(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: str = '',
    ) -> AsyncIterator[str]:
        async def _gen() -> AsyncIterator[str]:
            if not chunks:
                yield NO_EVIDENCE_PROMPT
                return
            context = self.format_context(chunks)
            prompt = RAG_ANSWER_PROMPT.format(question=question, context=context, history=history or '无')
            async for chunk in self.llm.stream(
                messages=[
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': prompt},
                ],
            ):
                if chunk:
                    yield chunk
        return _gen()
