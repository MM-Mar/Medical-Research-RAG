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
    llm = _FakeLLM(payload='```json\n{"normalized_text": "帕金森", "terms": [{"alias": "X", "standard": "帕金森", "entity_type": "disease", "confidence": 0.5}]}\n```')
    n = MedicalTermNormalizer(llm_client=llm)
    text, terms = n.normalize("某种未知说法")
    assert text == "帕金森"
    assert terms[0].standard == "帕金森"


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
