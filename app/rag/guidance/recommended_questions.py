from __future__ import annotations
from typing import Any

from app.infra.llm import get_llm
from app.infra.logger import logger

RECOMMENDED_QUESTIONS_PROMPT = """基于以下医学问答，生成 3 个用户可能继续追问的问题。
问题：{question}
回答摘要：{answer_summary}
只返回 JSON 数组，例如 ["问题1", "问题2", "问题3"]"""


def generate_recommended_questions(
    question: str, answer: str, max_questions: int = 3
) -> list[str]:
    """推荐问题生成 —— 对标 Java 推荐引导。"""
    try:
        llm = get_llm()
        prompt = RECOMMENDED_QUESTIONS_PROMPT.format(
            question=question, answer_summary=(answer or "")[:800]
        )
        raw = llm.invoke_prompt(system="你是医学问答助手，只输出 JSON 数组。", user=prompt)
        import json
        import re

        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            items = json.loads(m.group())
            return [str(q).strip() for q in items if str(q).strip()][:max_questions]
    except Exception as e:
        logger.debug(f"recommended questions failed: {e}")
    return []
