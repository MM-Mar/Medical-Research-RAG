from __future__ import annotations

import pytest

from app.rag.medical.normalizer import MedicalTermNormalizer


class _FakeLLM:
    def __init__(self, payload: str | None = None, fail: bool = False):
        self.payload = payload or '{"normalized_text": "帕金森病", "terms": [{"alias": "突触核蛋白病", "standard": "帕金森", "entity_type": "Disease", "confidence": 0.9}]}'
        self.fail = fail
        self.calls = 0

    def invoke_prompt(self, system, user, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("llm down")
        return self.payload

    async def ainvoke_prompt(self, system, user, **kwargs):
        return self.invoke_prompt(system, user, **kwargs)


def test_rule_hit_does_not_call_llm():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("PD患者有哪些症状")
    assert "帕金森" in text
    assert terms and terms[0].source == "dictionary"
    assert llm.calls == 0


def test_llm_fallback_on_unknown_term():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("突触核蛋白病是什么病")
    assert llm.calls == 1
    assert terms and terms[0].source == "llm"
    assert terms[0].standard == "帕金森"
    assert terms[0].confidence == 0.9


def test_llm_fallback_skipped_when_disabled():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("突触核蛋白病是什么病", use_llm_fallback=False)
    assert llm.calls == 0
    assert terms == []


def test_llm_fallback_failure_degrades_to_rule():
    llm = _FakeLLM(fail=True)
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("突触核蛋白病是什么病")
    assert text == "突触核蛋白病是什么病"
    assert terms == []


def test_llm_fallback_caches_result():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    n.normalize("突触核蛋白病是什么病")
    n.normalize("突触核蛋白病是什么病")
    assert llm.calls == 1


def test_llm_payload_with_code_fence():
    llm = _FakeLLM(payload='```json\n{"normalized_text": "帕金森", "terms": [{"alias": "未知说法", "standard": "帕金森", "entity_type": "disease", "confidence": 0.5}]}\n```')
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("某种未知说法")
    assert text == "帕金森"
    assert terms[0].standard == "帕金森"


def test_llm_hallucinated_alias_is_dropped():
    """LLM 给出的 alias 不在原问题里时应丢弃，避免幻觉术语污染归一化结果。"""
    llm = _FakeLLM(payload='{"normalized_text": "帕金森", "terms": [{"alias": "X", "standard": "帕金森", "entity_type": "disease", "confidence": 0.5}]}')
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("某种未知说法")
    assert text == "某种未知说法"
    assert terms == []


def test_ascii_alias_requires_word_boundary():
    """PD/AD 等英文缩写不能被 update / PD-L1 这类子串误命中。"""
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    for q in ("update the table", "had a read", "ADULT", "PD-L1 表达"):
        text, terms = n.normalize(q, use_llm_fallback=False)
        assert text == q
        assert terms == []
    text, terms = n.normalize("PD 和 AD 的区别", use_llm_fallback=False)
    assert "帕金森" in text and "阿尔茨海默" in text
    assert {t.standard for t in terms} == {"帕金森", "阿尔茨海默"}


def test_empty_llm_result_is_cached():
    """LLM 返回空术语（否定结果）也应缓存，避免同一问题反复调 LLM。"""
    llm = _FakeLLM(payload='{"normalized_text": "突触核蛋白病是什么病", "terms": []}')
    n = MedicalTermNormalizer(llm_client=llm)
    n.normalize("突触核蛋白病是什么病")
    text, terms = n.normalize("突触核蛋白病是什么病")
    assert llm.calls == 1
    assert text == "突触核蛋白病是什么病"
    assert terms == []


def test_out_of_domain_skips_llm_when_required():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("今天天气怎么样", require_medical_domain=True)
    assert llm.calls == 0
    assert terms == []
    # 不强制领域时仍走 LLM 兜底
    n.normalize("今天天气怎么样")
    assert llm.calls == 1


def test_llm_payload_invalid_json_degrades():
    llm = _FakeLLM(payload="not json at all")
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("突触核蛋白病是什么病")
    assert text == "突触核蛋白病是什么病"
    assert terms == []


def test_llm_cache_eviction():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm, llm_cache_size=2)
    n.normalize("突触核蛋白病一")
    n.normalize("突触核蛋白病二")
    n.normalize("突触核蛋白病三")
    n.normalize("突触核蛋白病一")
    assert llm.calls == 4


@pytest.mark.asyncio
async def test_anormalize_llm_fallback():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = await n.anormalize("突触核蛋白病是什么病")
    assert llm.calls == 1
    assert terms and terms[0].source == "llm"


@pytest.mark.asyncio
async def test_anormalize_rule_hit_no_llm():
    llm = _FakeLLM()
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = await n.anormalize("PD患者有哪些症状")
    assert llm.calls == 0
    assert "帕金森" in text
