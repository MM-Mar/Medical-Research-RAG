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

# LLM 兜底归一化提示词：要求模型只输出 JSON，便于解析
LLM_NORMALIZE_PROMPT = """你是医学术语归一化助手。请把用户问题中的医学术语归一化为标准名称。

规则：
1. 只输出 JSON，不要解释。
2. 格式：{{"normalized_text": "归一化后的整句", "terms": [{{"alias": "原词", "standard": "标准名", "entity_type": "disease|drug|gene|protein|symptom|biomarker|unknown", "confidence": 0.0-1.0}}]}}
3. 没有识别到术语时返回 {{"normalized_text": "原句", "terms": []}}。
4. 标准名使用中文通用名；基因/蛋白/药物保留英文标准符号（如 LRRK2、Levodopa）。

用户问题：{question}"""


class MedicalTermNormalizer:
    """医学术语同义词归一化 —— 对标 Java MedicalTermDictionary

    策略：规则表优先（data/medical_terms.json，按长度降序匹配），未命中时由 LLM 兜底。
    LLM 不可用/失败时自动退化为纯规则结果，不影响主链路。
    """

    def __init__(self, terms_path: str | None = None, llm_client: Any | None = None) -> None:
        if terms_path is None:
            terms_path = str(Path(__file__).resolve().parent.parent.parent.parent / 'data' / 'medical_terms.json')
        self._terms_path = Path(terms_path)
        self._alias_map: dict[str, dict[str, Any]] = {}
        self._sorted_aliases: list[str] = []
        self._llm = llm_client
        self._llm_cache: dict[str, tuple[str, list[ResolvedTerm]]] = {}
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

    # ---------- 规则表匹配 ----------

    def _rule_normalize(self, text: str) -> tuple[str, list[ResolvedTerm]]:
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

    # ---------- LLM 兜底 ----------

    def _get_llm(self) -> Any | None:
        if self._llm is not None:
            return self._llm
        try:
            from app.config import settings
            if not settings.llm.deepseek_api_key:
                return None
            from app.infra.llm import get_llm
            self._llm = get_llm()
        except Exception:
            return None
        return self._llm

    @staticmethod
    def _parse_llm_payload(raw: str) -> dict[str, Any]:
        cleaned = (raw or '').strip()
        if cleaned.startswith('`'):
            body = cleaned.split('\n', 1)[-1] if '\n' in cleaned else cleaned.strip('`')
            cleaned = body.strip()
            if cleaned.endswith('```'):
                cleaned = cleaned[:-3].strip()
            cleaned = cleaned.strip('`').strip()
        m = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if m:
            cleaned = m.group(0)
        return json.loads(cleaned)

    def _llm_normalize_sync(self, text: str) -> tuple[str, list[ResolvedTerm]]:
        llm = self._get_llm()
        if llm is None:
            return text, []
        prompt = LLM_NORMALIZE_PROMPT.format(question=text)
        raw = llm.invoke_prompt(system='你是医学术语归一化助手，只输出 JSON。', user=prompt)
        data = self._parse_llm_payload(raw)
        terms: list[ResolvedTerm] = []
        for item in data.get('terms') or []:
            if not isinstance(item, dict):
                continue
            alias = str(item.get('alias') or '').strip()
            standard = str(item.get('standard') or '').strip()
            if not alias or not standard:
                continue
            etype = ENTITY_TYPE_MAP.get(str(item.get('entity_type') or 'Unknown').capitalize(), 'unknown')
            if etype == 'unknown' and str(item.get('entity_type') or '').lower() in ENTITY_TYPE_MAP:
                etype = ENTITY_TYPE_MAP[str(item['entity_type']).lower()]
            confidence = item.get('confidence', 0.8)
            try:
                confidence = max(0.0, min(1.0, float(confidence)))
            except (TypeError, ValueError):
                confidence = 0.8
            terms.append(ResolvedTerm(
                alias=alias,
                standard=standard,
                entity_type=etype,  # type: ignore[arg-type]
                source='llm',
                confidence=confidence,
            ))
        normalized_text = str(data.get('normalized_text') or text).strip() or text
        return normalized_text, terms

    async def _llm_normalize_async(self, text: str) -> tuple[str, list[ResolvedTerm]]:
        llm = self._get_llm()
        if llm is None:
            return text, []
        prompt = LLM_NORMALIZE_PROMPT.format(question=text)
        raw = await llm.ainvoke_prompt(system='你是医学术语归一化助手，只输出 JSON。', user=prompt)
        data = self._parse_llm_payload(raw)
        terms: list[ResolvedTerm] = []
        for item in data.get('terms') or []:
            if not isinstance(item, dict):
                continue
            alias = str(item.get('alias') or '').strip()
            standard = str(item.get('standard') or '').strip()
            if not alias or not standard:
                continue
            raw_type = str(item.get('entity_type') or 'Unknown')
            etype = ENTITY_TYPE_MAP.get(raw_type.capitalize(), 'unknown')
            confidence = item.get('confidence', 0.8)
            try:
                confidence = max(0.0, min(1.0, float(confidence)))
            except (TypeError, ValueError):
                confidence = 0.8
            terms.append(ResolvedTerm(
                alias=alias,
                standard=standard,
                entity_type=etype,  # type: ignore[arg-type]
                source='llm',
                confidence=confidence,
            ))
        normalized_text = str(data.get('normalized_text') or text).strip() or text
        return normalized_text, terms

    # ---------- 对外入口 ----------

    def normalize(self, text: str, use_llm_fallback: bool = True) -> tuple[str, list[ResolvedTerm]]:
        """同步归一化：规则表优先；未命中时走 LLM 兜底（可关闭）。"""
        if not text:
            return text, []
        result, resolved = self._rule_normalize(text)
        if resolved or not use_llm_fallback:
            return result, resolved

        cached = self._llm_cache.get(text)
        if cached is not None:
            return cached[0], list(cached[1])

        try:
            llm_text, llm_terms = self._llm_normalize_sync(text)
            if llm_terms:
                self._llm_cache[text] = (llm_text, llm_terms)
                logger.info(f'[normalizer] LLM fallback: {text[:30]} -> {llm_text[:30]}, terms={len(llm_terms)}')
            return llm_text, llm_terms
        except Exception as e:
            logger.debug(f'LLM normalization failed, fallback to rule result: {e}')
            return result, resolved

    async def anormalize(self, text: str, use_llm_fallback: bool = True) -> tuple[str, list[ResolvedTerm]]:
        """异步归一化（供 LangGraph 节点调用）。"""
        if not text:
            return text, []
        result, resolved = self._rule_normalize(text)
        if resolved or not use_llm_fallback:
            return result, resolved

        cached = self._llm_cache.get(text)
        if cached is not None:
            return cached[0], list(cached[1])

        try:
            llm_text, llm_terms = await self._llm_normalize_async(text)
            if llm_terms:
                self._llm_cache[text] = (llm_text, llm_terms)
                logger.info(f'[normalizer] LLM fallback(async): {text[:30]} -> {llm_text[:30]}, terms={len(llm_terms)}')
            return llm_text, llm_terms
        except Exception as e:
            logger.debug(f'Async LLM normalization failed, fallback to rule result: {e}')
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
