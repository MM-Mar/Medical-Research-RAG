from __future__ import annotations

import asyncio

import pytest

from app.infra.neo4j_client import Neo4jClient


def test_neo4j_unavailable_returns_empty(monkeypatch):
    client = Neo4jClient()
    client.uri = "bolt://127.0.0.1:1"  # 不可达
    client._available = False
    assert client.is_available is False
    assert client.run("MATCH (n) RETURN n") == []
    client.close()


def test_neo4j_run_when_driver_available(monkeypatch):
    client = Neo4jClient()

    class _Result(list):
        pass

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def run(self, cypher, params):
            return [{"name": "帕金森"}, {"name": "LRRK2"}]

    class _Driver:
        def session(self, database=None):
            return _Session()

        def close(self):
            pass

    client._driver = _Driver()
    client._available = True
    rows = client.run("MATCH (n) RETURN n", {"x": 1})
    assert len(rows) == 2
    client.close()
    assert client._driver is None


def test_neo4j_run_query_error_returns_empty():
    client = Neo4jClient()

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def run(self, cypher, params):
            raise RuntimeError("cypher error")

    class _Driver:
        def session(self, database=None):
            return _Session()

    client._driver = _Driver()
    client._available = True
    assert client.run("bad cypher") == []
