from __future__ import annotations
from typing import Any
from pydantic import BaseModel
from app.infra.llm import get_llm
from app.infra.logger import logger


REWRITE_PROMPT = """你是医学查询改写专家。将用户问题拆分为 2-4 个子问题用于独立检索。

原问题: {question}
对话历史摘要: {history_summary}

要求:
1. 每个子问题必须可独立检索（包含完整上下文）
2. 覆盖原问题的不同角度（病因/症状/治疗/靶点等）
3. 保留关键实体名（帕金森/LRRK2/左旋多巴...）

请以 JSON 数组返回: ["子问题1", "子问题2", ...]"""


class RewriteResult(BaseModel):
    original: str
    sub_queries: list[str]
    should_rewrite: bool


class QueryRewriter:
    """查询改写 —— 对标 Java QueryRewriteService

    将复杂问题拆分为多个子查询独立检索，合并结果
    """

    def __init__(self, max_sub_queries: int = 4) -> None:
        self.llm = get_llm()
        self.max_sub = max_sub_queries

    def rewrite(
        self,
        question: str,
        history_summary: str = '',
        force: bool = False,
    ) -> RewriteResult:
        if not force and len(question) < 15 and '?' not in question and '？' not in question:
            return RewriteResult(original=question, sub_queries=[question], should_rewrite=False)

        prompt = REWRITE_PROMPT.format(question=question, history_summary=history_summary or '无')
        try:
            raw = self.llm.invoke_prompt(system='你是医学查询改写专家。只输出 JSON 数组。', user=prompt)
            parsed = self._parse_sub_queries(raw)
            if parsed:
                return RewriteResult(original=question, sub_queries=parsed[:self.max_sub], should_rewrite=True)
        except Exception as e:
            logger.warning(f'Query rewrite failed: {e}')

        return RewriteResult(original=question, sub_queries=[question], should_rewrite=False)

    @staticmethod
    def _parse_sub_queries(raw: str) -> list[str]:
        import re as _re
        import json as _json
        m = _re.search(r'\[.*\]', raw, _re.DOTALL)
        if not m:
            return []
        subs = _json.loads(m.group())
        return [s for s in subs if isinstance(s, str) and s.strip()]

    async def arewrite(self, question: str, history_summary: str = '', force: bool = False) -> RewriteResult:
        if not force and len(question) < 15 and '?' not in question and '？' not in question:
            return RewriteResult(original=question, sub_queries=[question], should_rewrite=False)

        prompt = REWRITE_PROMPT.format(question=question, history_summary=history_summary or '无')
        try:
            raw = await self.llm.ainvoke_prompt(system='你是医学查询改写专家。只输出 JSON 数组。', user=prompt)
            parsed = self._parse_sub_queries(raw)
            if parsed:
                return RewriteResult(original=question, sub_queries=parsed[:self.max_sub], should_rewrite=True)
        except Exception as e:
            logger.warning(f'Async query rewrite failed: {e}')

        return RewriteResult(original=question, sub_queries=[question], should_rewrite=False)
