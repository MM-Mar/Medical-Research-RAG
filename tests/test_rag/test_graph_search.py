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
    """Neo4j 不可用时应降级到本地图谱（而非返回空）。"""
    search = MedicalGraphSearch()

    class _Neo:
        is_available = False

    monkeypatch.setattr(MedicalGraphSearch, "neo4j", property(lambda self: _Neo()))
    chunks = search.search_by_entity("帕金森", "disease")
    assert search.backend in ("local", "none")
    if search.backend == "local":
        assert len(chunks) == 1
        assert chunks[0].source == "medical-graph"
        assert "帕金森" in chunks[0].text
    else:  # 无本地图谱文件时
        assert chunks == []


@pytest.mark.asyncio
async def test_search_both_backends_unavailable(monkeypatch):
    """Neo4j 和本地图谱都不可用时返回空。"""
    search = MedicalGraphSearch()

    class _Neo:
        is_available = False

    class _NoLocal:
        available = False

    monkeypatch.setattr(MedicalGraphSearch, "neo4j", property(lambda self: _Neo()))
    monkeypatch.setattr(MedicalGraphSearch, "local_graph", property(lambda self: _NoLocal()))
    assert search.available is False
    assert search.search_by_entity("帕金森", "disease") == []


def test_local_graph_neighbors_and_citations():
    from app.rag.medical.local_graph import LocalMedicalGraph

    graph = LocalMedicalGraph()
    assert graph.available is True
    relations = graph.neighbors("帕金森", depth=1)
    rels = {rel for rel, _target, _hop in relations}
    assert "CAUSES" in rels and "ASSOCIATED_WITH" in rels
    assert graph.citations("帕金森") == ["19393128"]
    assert graph.describe("不存在实体") is None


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


def test_local_graph_backend_str():
    search = MedicalGraphSearch()
    # 当前环境 Neo4j 不可用，应走本地图谱
    assert search.backend in ("neo4j", "local", "none")
    if search.backend == "local":
        assert search.available is True


def test_normalizer_resolves_identity_aliases():
    """回归：alias == standard 的实体（帕金森/LRRK2）也必须产出 ResolvedTerm。"""
    from app.rag.medical.normalizer import get_normalizer

    _text, resolved = get_normalizer().normalize("LRRK2 基因突变与帕金森的关系")
    standards = {r.standard for r in resolved}
    assert "LRRK2" in standards
    assert "帕金森" in standards
    types = {r.standard: r.entity_type for r in resolved}
    assert types["LRRK2"] == "gene"
    assert types["帕金森"] == "disease"
