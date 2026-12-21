from __future__ import annotations
import json
import re
from typing import Any

from app.infra.llm import get_llm
from app.infra.logger import logger


class GuidanceDecision:
    """引导决策 —— 对标 Java GuidanceDecision。"""

    NONE = "none"
    PROMPT = "prompt"

    def __init__(self, action: str = NONE, prompt: str | None = None) -> None:
        self.action = action
        self.prompt = prompt

    @classmethod
    def none(cls) -> "GuidanceDecision":
        return cls(cls.NONE, None)

    @classmethod
    def prompt_decision(cls, prompt: str) -> "GuidanceDecision":
        return cls(cls.PROMPT, prompt)

    @property
    def is_prompt(self) -> bool:
        return self.action == self.PROMPT


class AmbiguityLLMChecker:
    """LLM 歧义确认 —— 对标 Java AmbiguityLLMChecker。"""

    def __init__(self, llm: Any | None = None) -> None:
        self._llm = llm

    def check_ambiguity(self, question: str, candidates: list[dict[str, Any]]) -> bool:
        if not candidates:
            return False
        try:
            llm = self._llm or get_llm()
            candidates_text = "\n".join(
                f"- {c.get('name', '')}: {c.get('description', '')}" for c in candidates
            )
            prompt = (
                "判断以下问题在给定候选项之间是否存在歧义。只返回 JSON："
                '{"ambiguous": true/false, "reason": "..."}\n\n'
                f"问题：{question}\n候选项：\n{candidates_text}"
            )
            raw = llm.invoke_prompt(system="你是歧义判定助手，只输出 JSON。", user=prompt)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
            data = json.loads(cleaned)
            return bool(data.get("ambiguous", False))
        except Exception as e:
            logger.debug(f"ambiguity check failed, skip clarification: {e}")
            return False


class IntentGuidanceService:
    """意图澄清引导服务 —— 对标 Java IntentGuidanceService。

    当检索/分类结果存在多个候选意图时，生成澄清问题引导用户选择。
    """

    def __init__(self, llm: Any | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.checker = AmbiguityLLMChecker(llm)

    def detect_ambiguity(
        self, question: str, candidates: list[dict[str, Any]], use_llm: bool = False
    ) -> GuidanceDecision:
        if not self.enabled or len(candidates) < 2:
            return GuidanceDecision.none()
        if use_llm and not self.checker.check_ambiguity(question, candidates):
            return GuidanceDecision.none()
        return GuidanceDecision.prompt_decision(self.build_prompt(question, candidates))

    @staticmethod
    def build_prompt(question: str, candidates: list[dict[str, Any]]) -> str:
        options = "\n".join(
            f"{i}. {c.get('name', '')}：{c.get('description', '')}"
            for i, c in enumerate(candidates, start=1)
        )
        return (
            f"您的问题「{question}」可能涉及多个方向，请先确认您想了解：\n{options}\n"
            "请回复对应编号或补充说明。"
        )

    @staticmethod
    def extract_options(text: str) -> list[str]:
        return [line.strip() for line in re.findall(r"^\d+\.\s*(.+)$", text, re.M)]
