from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
from app.core.entities import GuardResult
from app.infra.logger import logger


class MedicalAnswerGuard:
    """医疗可信生成校验 —— 对标 Java MedicalAnswerGuard

    三重拒答: 高风险问题 / 非医学领域 / 无证据
    """

    def __init__(self, keywords_path: str | None = None) -> None:
        if keywords_path is None:
            keywords_path = str(Path(__file__).resolve().parent.parent.parent.parent / 'data' / 'guard_keywords.json')
        self._path = Path(keywords_path)
        self._high_risk: set[str] = set()
        self._domain: set[str] = set()
        self._high_risk_template: str = ''
        self._out_of_domain_msg: str = ''
        self._no_evidence_msg: str = ''
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            logger.warning(f'Guard keywords not found: {self._path}')
            return
        with open(self._path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self._high_risk = set(data.get('high_risk_keywords', []))
        self._domain = set(data.get('medical_domain_keywords', []))
        self._high_risk_template = data.get('high_risk_denial_template', '')
        self._out_of_domain_msg = data.get('out_of_domain_denial', '')
        self._no_evidence_msg = data.get('no_evidence_denial', '')

    def check(self, question: str, has_evidence: bool) -> GuardResult:
        hit_risk = self._match(question, self._high_risk)
        if hit_risk:
            msg = self._high_risk_template.replace('{keywords}', '、'.join(hit_risk))
            return GuardResult(decision='high_risk', message=msg, matched_keywords=hit_risk)

        if not self._match(question, self._domain):
            return GuardResult(decision='out_of_domain', message=self._out_of_domain_msg)

        if not has_evidence:
            return GuardResult(decision='no_evidence', message=self._no_evidence_msg)

        return GuardResult(decision='pass')

    @staticmethod
    def _match(text: str, keywords: set[str]) -> list[str]:
        hits = []
        for kw in keywords:
            if kw and kw.lower() in text.lower():
                hits.append(kw)
        return hits


@lru_cache(maxsize=1)
def get_guard() -> MedicalAnswerGuard:
    return MedicalAnswerGuard()
