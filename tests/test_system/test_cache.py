from __future__ import annotations

import pytest

from app.system.cache import RedisCache, get_cache


class _FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    def setex(self, key, ttl, value):
        self.store[key] = value

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value


def test_guard_cache_roundtrip():
    cache = RedisCache()
    cache._redis = _FakeRedis()
    cache.cache_guard("q1", "pass")
    assert cache.get_guard("q1") == "pass"
    assert cache.get_guard("missing") is None


def test_rag_result_cache_roundtrip():
    cache = RedisCache()
    cache._redis = _FakeRedis()
    cache.cache_rag_result("q2", {"answer": "a"})
    assert cache.get_rag_result("q2") == {"answer": "a"}


def test_session_cache_roundtrip():
    cache = RedisCache()
    cache._redis = _FakeRedis()
    cache.cache_session("t1", {"history": []})
    assert cache.get_session("t1") == {"history": []}


def test_cache_swallows_redis_errors():
    cache = RedisCache()

    class _Boom:
        def get(self, key):
            raise RuntimeError("redis down")

        def setex(self, *a, **k):
            raise RuntimeError("redis down")

    cache._redis = _Boom()
    cache.cache_guard("q", "pass")
    assert cache.get_guard("q") is None
    cache.cache_rag_result("q", {})
    assert cache.get_rag_result("q") is None
    cache.cache_session("t", {})
    assert cache.get_session("t") is None


def test_get_cache_singleton():
    assert get_cache() is get_cache()
