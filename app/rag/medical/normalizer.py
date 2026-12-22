from __future__ import annotations
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from app.core.entities import ResolvedTerm
from app.infra.logger import logger


ENTITY_TYPE_MAP = {
    'Disease': 'disease', 'Drug': 'drug', 'Gene': 'gene',
    'Protein': 'protein', 'Symptom': 'symptom', 'Biomarker': 'biomarker',
    'Unknown': 'unknown',
}


class MedicalTermNormalizer:
    """医学术语同义词归一化 —— 对标 Java MedicalTermDictionary

    从 data/medical_terms.json 加载同义词表，按长度降序匹配避免短词先命中。
    LLM 兜底归一化在 agent 层处理，这里只做确定性字典匹配。
    """

    def __init__(self, terms_path: str | None = None) -> None:
        if terms_path is None:
            terms_path = str(Path(__file__).resolve().parent.parent.parent.parent / 'data' / 'medical_terms.json')
        self._terms_path = Path(terms_path)
        self._alias_map: dict[str, dict[str, Any]] = {}
        self._sorted_aliases: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self._terms_path.exists():
            logger.warning(f'Medical terms file not found: {self._terms_path}')
            return
        with open(self._terms_path, 'r', encoding='utf-8') as f:
            terms = json.load(f)
        alias_map: dict[str, dict[str, Any]] = {}
        for t in terms:
            key = t['alias'].lower()
            if key not in alias_map:
                alias_map[key] = {
                    'standard': t['standard'],
                    'entity_type': ENTITY_TYPE_MAP.get(t.get('entity_type', 'Unknown'), 'unknown'),
                }
        self._alias_map = alias_map
        self._sorted_aliases = sorted(alias_map.keys(), key=len, reverse=True)
        logger.info(f'MedicalTermNormalizer loaded {len(alias_map)} aliases')

    def normalize(self, text: str) -> tuple[str, list[ResolvedTerm]]:
        if not text:
            return text, []
        resolved: list[ResolvedTerm] = []
        result = text
        for alias_lower in self._sorted_aliases:
            entry = self._alias_map[alias_lower]
            pattern = re.compile(re.escape(alias_lower), re.IGNORECASE)
            if pattern.search(result):
                standard = entry['standard']
                # 即使 alias 与 standard 相同（如 "帕金森"/"LRRK2" 本身），也要产出 ResolvedTerm，
                # 否则这些实体不会被识别，图谱通道拿不到实体而空跑
                if alias_lower != standard.lower():
                    result = pattern.sub(standard, result)
                    resolved.append(ResolvedTerm(
                        alias=alias_lower,
                        standard=standard,
                        entity_type=entry['entity_type'],
                        source='dictionary',
                        confidence=1.0,
                    ))
                elif standard not in {r.standard for r in resolved}:
                    resolved.append(ResolvedTerm(
                        alias=alias_lower,
                        standard=standard,
                        entity_type=entry['entity_type'],
                        source='dictionary',
                        confidence=1.0,
                    ))
        return result, resolved

    def find_entity(self, text: str) -> list[ResolvedTerm]:
        _, resolved = self.normalize(text)
        return resolved

    @property
    def size(self) -> int:
        return len(self._alias_map)


@lru_cache(maxsize=1)
def get_normalizer() -> MedicalTermNormalizer:
    return MedicalTermNormalizer()

