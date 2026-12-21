from __future__ import annotations

import pytest

from app.api.v1 import eval as eval_mod


@pytest.fixture()
def fake_services(monkeypatch):
    from app.api import deps

    class _Rag:
        def query(self, q, thread_id=None, user_id=None):
            return {
                "answer": "RAG 回答",
                "citations": [{"index": 1}],
                "guard_result": None,
            }

        async def aquery(self, q, thread_id=None, user_id=None):
            return self.query(q, thread_id, user_id)

    monkeypatch.setattr(deps, "_rag_service", _Rag())
    return _Rag()


def test_run_eval_builtin(fake_services):
    resp = eval_mod.run_eval(eval_mod.EvalRunRequest(questions=["帕金森症状"], use_agent=False))
    assert resp.total == 1
    assert resp.results[0]["question"] == "帕金森症状"
    assert "eval" in resp.results[0]


def test_run_eval_agent_mode(fake_services, monkeypatch):
    from app.api import deps

    class _Agent:
        def query(self, q, thread_id=None):
            return {"final_answer": "agent", "researcher_citations": []}

    monkeypatch.setattr(deps, "_agent_service", _Agent())
    resp = eval_mod.run_eval(eval_mod.EvalRunRequest(questions=["q"], use_agent=True))
    assert resp.results[0]["mode"] == "agent"


def test_run_eval_error_recorded(monkeypatch):
    from app.api import deps

    def _boom(*a, **k):
        raise RuntimeError("eval down")

    monkeypatch.setattr(deps, "run_chat", _boom)
    resp = eval_mod.run_eval(eval_mod.EvalRunRequest(questions=["q"]))
    assert "error" in resp.results[0]


def test_latest_results_missing(monkeypatch, tmp_path):
    import pathlib

    monkeypatch.setattr(pathlib.Path, "exists", lambda self: False)
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        eval_mod.latest_results()
    assert exc.value.status_code == 404


def test_latest_results_present(monkeypatch):
    import json
    import pathlib

    monkeypatch.setattr(pathlib.Path, "exists", lambda self: True)
    monkeypatch.setattr(pathlib.Path, "read_text", lambda self, encoding=None: json.dumps([{"q": 1}]))
    out = eval_mod.latest_results()
    assert out["results"] == [{"q": 1}]
