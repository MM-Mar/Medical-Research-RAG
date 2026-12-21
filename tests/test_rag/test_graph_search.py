from __future__ import annotations

import pytest

from app.rag.medical.graph_search import CYPHER_TEMPLATES, MedicalGraphSearch


def test_seven_templates():
    assert len(CYPHER_TEMPLATES) == 7


def test_templates_use_named_params():
    """Cypher 必须用具名参数 $name，禁止占位空参数（防注入 & 保证可执行）。"""
    for tpl in CYPHER_TEMPLATES:
        assert "$name" in tpl.query, f"{tpl.name} 缺少 $name 参数"
        assert "{name: }" not in tpl.query, f"{tpl.name} 仍有空占位"


def test_entity_types_covered():
    types = {t.entity_type for t in CYPHER_TEMPLATES}
    assert {"disease", "drug", "gene", "protein", "pathway"} <= types


@pytest.mark.asyncio
async def test_search_skips_when_neo4j_unavailable(monkeypatch):
    search = MedicalGraphSearch()

    class _Neo:
        is_available = False

    monkeypatch.setattr(MedicalGraphSearch, "neo4j", property(lambda self: _Neo()))
    assert search.search_by_entity("帕金森", "disease") == []
    assert search.available is False


def test_search_dispatches_matching_templates(monkeypatch):
    calls = []

    class _Neo:
        is_available = True

        def run(self, cypher, params):
            calls.append((cypher, params))
            return [{"disease": params.get("name", "帕金森"), "target": "LRRK2"}]

    search = MedicalGraphSearch()
    monkeypatch.setattr(MedicalGraphSearch, "neo4j", property(lambda self: _Neo()))
    chunks = search.search_by_entity("帕金森", "disease")
    # 3 条 disease 模板
    assert len(chunks) == 3
    assert all(c.source == "medical-graph" for c in chunks)
    assert all(c.graph_path for c in chunks)
    assert all(calls[i][1] == {"name": "帕金森"} for i in range(len(calls)))
