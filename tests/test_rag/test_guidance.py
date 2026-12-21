from __future__ import annotations

import pytest

from app.rag.guidance import GuidanceDecision, IntentGuidanceService
from app.rag.guidance.recommended_questions import generate_recommended_questions


def test_guidance_decision():
    assert GuidanceDecision.none().is_prompt is False
    d = GuidanceDecision.prompt_decision("请选择")
    assert d.is_prompt is True
    assert d.prompt == "请选择"


def test_detect_ambiguity_needs_two_candidates():
    svc = IntentGuidanceService()
    assert svc.detect_ambiguity("q", [{"name": "A"}]).is_prompt is False


def test_detect_ambiguity_builds_prompt():
    svc = IntentGuidanceService()
    decision = svc.detect_ambiguity(
        "LRRK2 有什么作用",
        [{"name": "基因功能", "description": "机制"}, {"name": "疾病关联", "description": "临床"}],
    )
    assert decision.is_prompt
    assert "1. 基因功能" in decision.prompt
    assert "2. 疾病关联" in decision.prompt


def test_extract_options():
    text = "1. 机制\n2. 治疗\n3. 预防"
    assert IntentGuidanceService.extract_options(text) == ["机制", "治疗", "预防"]


def test_recommended_questions_without_llm(monkeypatch):
    class _BadLLM:
        def invoke_prompt(self, **kwargs):
            raise RuntimeError("no llm")

    import app.rag.guidance.recommended_questions as mod

    monkeypatch.setattr(mod, "get_llm", lambda: _BadLLM())
    assert generate_recommended_questions("q", "a") == []


def test_recommended_questions_parses_json(monkeypatch):
    class _LLM:
        def invoke_prompt(self, **kwargs):
            return '["左旋多巴副作用有哪些", "PD 早期症状", "LRRK2 靶向药"]'

    import app.rag.guidance.recommended_questions as mod

    monkeypatch.setattr(mod, "get_llm", lambda: _LLM())
    out = generate_recommended_questions("q", "a", max_questions=2)
    assert out == ["左旋多巴副作用有哪些", "PD 早期症状"]
