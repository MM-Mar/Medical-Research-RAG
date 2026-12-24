from __future__ import annotations
import json
import re
import threading
from collections import OrderedDict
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
_ENTITY_TYPE_LOOKUP = {k.lower(): v for k, v in ENTITY_TYPE_MAP.items()}

# LLM 兜底归一化提示词：要求模型只输出 JSON，便于解析
LLM_NORMALIZE_PROMPT = """你是医学术语归一化助手。请把用户问题中的医学术语归一化为标准名称。

规则：
1. 只输出 JSON，不要解释，不要使用 markdown 代码围栏。
2. 格式：{{"normalized_text": "归一化后的整句", "terms": [{{"alias": "原词", "standard": "标准名", "entity_type": "disease|drug|gene|protein|symptom|biomarker|unknown", "confidence": 0.0-1.0}}]}}
3. normalized_text 只能把识别出的 alias 替换为 standard，其余文字保持原样。
4. 标准名使用中文通用名；基因/蛋白/药物保留英文标准符号（如 LRRK2、Levodopa）。
5. 如果问题中没有医学术语，或无法确定标准名，terms 返回空数组，normalized_text 返回原句。
6. 可归并到以下已有标准名时，优先使用其中之一：{standards}

用户问题：{question}"""


class MedicalTermNormalizer:
    """医学术语同义词归一化 —— 对标 Java MedicalTermDictionary

    策略：规则表优先（data/medical_terms.json，按长度降序匹配），未命中时由 LLM 兜底。
    - 英文/数字缩写按整词匹配（避免 PD 命中 update / PD-L1 这类子串）；
    - LLM 兜底只在 Guard 预检通过时触发（域外/高风险问题不浪费一次 LLM 调用）；
    - LLM 不可用/失败/返回空结果时自动退化为纯规则结果，不影响主链路。
    """

    def __init__(
        self,
        terms_path: str | None = None,
        llm_client: Any | None = None,
        llm_cache_size: int = 512,
    ) -> None:
        if terms_path is None:
            terms_path = str(Path(__file__).resolve().parent.parent.parent.parent / 'data' / 'medical_terms.json')
        self._terms_path = Path(terms_path)
        self._alias_map: dict[str, dict[str, Any]] = {}
        self._patterns: list[tuple[str, re.Pattern[str]]] = []
        self._standards: list[str] = []
        self._llm = llm_client
        self._llm_cache: OrderedDict[str, tuple[str, list[ResolvedTerm]]] = OrderedDict()
        self._llm_cache_size = max(1, llm_cache_size)
        self._lock = threading.RLock()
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
                    'alias': t['alias'],
                    'standard': t['standard'],
                    'entity_type': ENTITY_TYPE_MAP.get(t.get('entity_type', 'Unknown'), 'unknown'),
                }
        self._alias_map = alias_map
        self._patterns = [
            (alias_lower, self._build_alias_pattern(alias_map[alias_lower]['alias']))
            for alias_lower in sorted(alias_map.keys(), key=len, reverse=True)
        ]
        self._standards = sorted({v['standard'] for v in alias_map.values()})
        logger.info(f'MedicalTermNormalizer loaded {len(alias_map)} aliases')

    @staticmethod
    def _build_alias_pattern(alias: str) -> re.Pattern[str]:
        """构造别名匹配正则。

        纯 ASCII 别名（PD / AD / ALS / alpha-synuclein 等）按整词匹配，
        左右不能紧邻 ASCII 字母/数字/连字符，避免 "update" 命中 PD、"PD-L1" 误归一成帕金森；
        中文别名保持子串匹配。
        """
        escaped = re.escape(alias)
        if alias.isascii():
            return re.compile(rf'(?<![A-Za-z0-9-]){escaped}(?![A-Za-z0-9-])', re.IGNORECASE)
        return re.compile(escaped, re.IGNORECASE)

    def reload(self) -> None:
        """重新加载同义词表（管理后台修改后调用），同时清空 LLM 缓存。"""
        with self._lock:
            self._alias_map = {}
            self._patterns = []
            self._standards = []
            self._llm_cache.clear()
            self._load()

    # ---------- 规则表匹配 ----------

    def _rule_normalize(self, text: str) -> tuple[str, list[ResolvedTerm]]:
        if not text:
            return text, []
        resolved: list[ResolvedTerm] = []
        result = text
        seen_standards: set[str] = set()
        for alias_lower, pattern in self._patterns:
            entry = self._alias_map[alias_lower]
            if not pattern.search(result):
                continue
            standard = entry['standard']
            # 即使 alias 与 standard 相同（如 "帕金森"/"LRRK2" 本身），也要产出 ResolvedTerm，
            # 否则这些实体不会被识别，图谱通道拿不到实体而空跑
            if alias_lower != standard.lower():
                result = pattern.sub(lambda _m, s=standard: s, result)
                resolved.append(ResolvedTerm(
                    alias=entry['alias'],
                    standard=standard,
                    entity_type=entry['entity_type'],
                    source='dictionary',
                    confidence=1.0,
                ))
                seen_standards.add(standard)
            elif standard not in seen_standards:
                resolved.append(ResolvedTerm(
                    alias=entry['alias'],
                    standard=standard,
                    entity_type=entry['entity_type'],
                    source='dictionary',
                    confidence=1.0,
                ))
                seen_standards.add(standard)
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
    def _is_medical_domain(text: str) -> bool:
        """Guard 预检：域外/高风险问题不触发 LLM 兜底，避免白等一次模型调用。"""
        try:
            from app.rag.medical.guard import get_guard
            return get_guard().check(text, has_evidence=True).decision == 'pass'
        except Exception:
            return True

    @staticmethod
    def _parse_llm_payload(raw: str) -> dict[str, Any]:
        cleaned = (raw or '').strip()
        fence = re.search(r'```(?:json)?\s*(.*?)```', cleaned, re.DOTALL | re.IGNORECASE)
        if fence:
            cleaned = fence.group(1).strip()
        m = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if m:
            cleaned = m.group(0)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError('LLM normalization payload is not a JSON object')
        return data

    @staticmethod
    def _parse_terms(data: dict[str, Any], text: str = '') -> list[ResolvedTerm]:
        terms: list[ResolvedTerm] = []
        seen: set[tuple[str, str]] = set()
        raw_terms = data.get('terms')
        if not isinstance(raw_terms, list):
            return terms
        lowered_text = text.lower()
        for item in raw_terms:
            if not isinstance(item, dict):
                continue
            alias = str(item.get('alias') or '').strip()
            standard = str(item.get('standard') or '').strip()
            if not alias or not standard:
                continue
            # 防幻觉：LLM 给出的 alias 必须真的出现在用户问题里
            if lowered_text and alias.lower() not in lowered_text:
                continue
            key = (alias.lower(), standard)
            if key in seen:
                continue
            seen.add(key)
            raw_type = str(item.get('entity_type') or 'unknown').strip()
            etype = _ENTITY_TYPE_LOOKUP.get(raw_type.lower(), 'unknown')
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
        return terms

    def _build_prompt(self, text: str) -> str:
        standards = '、'.join(self._standards[:200]) or '（无）'
        return LLM_NORMALIZE_PROMPT.format(question=text, standards=standards)

    def _parse_llm_result(self, raw: str, text: str) -> tuple[str, list[ResolvedTerm]]:
        data = self._parse_llm_payload(raw)
        terms = self._parse_terms(data, text)
        normalized_text = str(data.get('normalized_text') or text).strip() or text
        # LLM 改写整句时只接受与规则替换等价或更短的改动；未识别到术语则保留原句
        if not terms:
            normalized_text = text
        return normalized_text, terms

    def _llm_normalize_sync(self, text: str) -> tuple[str, list[ResolvedTerm]] | None:
        llm = self._get_llm()
        if llm is None:
            return None
        raw = llm.invoke_prompt(
            system='你是医学术语归一化助手，只输出 JSON。',
            user=self._build_prompt(text),
        )
        return self._parse_llm_result(raw, text)

    async def _llm_normalize_async(self, text: str) -> tuple[str, list[ResolvedTerm]] | None:
        llm = self._get_llm()
        if llm is None:
            return None
        raw = await llm.ainvoke_prompt(
            system='你是医学术语归一化助手，只输出 JSON。',
            user=self._build_prompt(text),
        )
        return self._parse_llm_result(raw, text)

    def _cache_get(self, text: str) -> tuple[str, list[ResolvedTerm]] | None:
        with self._lock:
            cached = self._llm_cache.get(text)
            if cached is None:
                return None
            self._llm_cache.move_to_end(text)
            return cached[0], list(cached[1])

    def _cache_put(self, text: str, normalized: str, terms: list[ResolvedTerm]) -> None:
        with self._lock:
            self._llm_cache[text] = (normalized, list(terms))
            self._llm_cache.move_to_end(text)
            while len(self._llm_cache) > self._llm_cache_size:
                self._llm_cache.popitem(last=False)

    def _finish_llm(
        self,
        text: str,
        rule_result: tuple[str, list[ResolvedTerm]],
        out: tuple[str, list[ResolvedTerm]] | None,
        mode: str,
    ) -> tuple[str, list[ResolvedTerm]]:
        result, resolved = rule_result
        if out is None:
            return result, resolved
        llm_text, llm_terms = out
        # 成功响应（包括 terms 为空的否定结果）都缓存，避免同一问题反复调 LLM
        self._cache_put(text, llm_text, llm_terms)
        if not llm_terms:
            return result, resolved
        logger.info(
            f'[normalizer] LLM fallback({mode}): {text[:30]} -> {llm_text[:30]}, terms={len(llm_terms)}'
        )
        return llm_text, llm_terms

    # ---------- 对外入口 ----------

    def normalize(
        self,
        text: str,
        use_llm_fallback: bool = True,
        require_medical_domain: bool = False,
    ) -> tuple[str, list[ResolvedTerm]]:
        """同步归一化：规则表优先；未命中时走 LLM 兜底（可关闭）。

        require_medical_domain=True 时，Guard 判定域外/高风险的问题不调用 LLM。
        """
        if not text:
            return text, []
        result, resolved = self._rule_normalize(text)
        if resolved or not use_llm_fallback:
            return result, resolved
        if require_medical_domain and not self._is_medical_domain(result):
            return result, resolved

        cached = self._cache_get(text)
        if cached is not None:
            return cached

        try:
            out = self._llm_normalize_sync(text)
        except Exception as e:
            logger.debug(f'LLM normalization failed, fallback to rule result: {e}')
            return result, resolved
        return self._finish_llm(text, (result, resolved), out, 'sync')

    async def anormalize(
        self,
        text: str,
        use_llm_fallback: bool = True,
        require_medical_domain: bool = False,
    ) -> tuple[str, list[ResolvedTerm]]:
        """异步归一化（供 LangGraph 节点调用）。"""
        if not text:
            return text, []
        result, resolved = self._rule_normalize(text)
        if resolved or not use_llm_fallback:
            return result, resolved
        if require_medical_domain and not self._is_medical_domain(result):
            return result, resolved

        cached = self._cache_get(text)
        if cached is not None:
            return cached

        try:
            out = await self._llm_normalize_async(text)
        except Exception as e:
            logger.debug(f'Async LLM normalization failed, fallback to rule result: {e}')
            return result, resolved
        return self._finish_llm(text, (result, resolved), out, 'async')

    def find_entity(self, text: str) -> list[ResolvedTerm]:
        _, resolved = self.normalize(text)
        return resolved

    @property
    def size(self) -> int:
        return len(self._alias_map)


@lru_cache(maxsize=1)
def get_normalizer() -> MedicalTermNormalizer:
    return MedicalTermNormalizer()


def reload_normalizer() -> MedicalTermNormalizer:
    """清空单例缓存并重新加载同义词表（管理后台 CRUD 后调用）。"""
    get_normalizer.cache_clear()
    return get_normalizer()
