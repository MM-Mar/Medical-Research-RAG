from __future__ import annotations
import re

from app.core.entities import RetrievedChunk
from app.infra.logger import logger

# 高风险/诊断类关键词：答案中出现即视为需要二次校验
_HEDGE_MARKERS = ("可能", "或许", "建议", "目前证据", "尚未", "不确定", "请咨询")


class MedicalAnswerGuardPost:
    """后置可信守卫 —— 对标 Java MedicalAnswerGuard 的二次校验。

    在生成后检查：幻觉信号（无引用）、过度断言（高风险词 + 无 hedge）、空答案。
    """

    HIGH_RISK_TERMS = ("剂量", "mg", "处方", "手术")

    def check(self, answer: str, citations: list[dict] | None = None) -> tuple[str, str | None]:
        """返回 (decision, message)。decision: pass / high_risk / no_evidence。"""
        if not answer or not answer.strip():
            return "no_evidence", "生成的答案为空，已拦截。"

        has_citation = bool(citations) or bool(re.search(r"\[[1-9]\d*\]", answer))
        if not has_citation:
            return "no_evidence", "答案未标注任何引用来源，可能不基于证据，已拦截。"

        hit = [t for t in self.HIGH_RISK_TERMS if t.lower() in answer.lower()]
        if hit and not any(m in answer for m in _HEDGE_MARKERS):
            return (
                "high_risk",
                f"答案涉及 [{', '.join(hit)}] 且缺少风险提示，已拦截。请咨询专业医生。",
            )
        logger.debug("post guard pass")
        return "pass", None


def evidence_gate(chunks: list[RetrievedChunk]) -> bool:
    """证据门控 —— 对标 Java evidence_gate：无证据则拒答。"""
    return bool(chunks)
