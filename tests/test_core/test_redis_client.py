from __future__ import annotations

import time

from app.infra.redis_client import RedisClient


def test_redis_connect_timeout_fast_fail(monkeypatch):
    """Redis 未启动时必须快速失败，不能卡到系统 TCP 超时。"""
    client = RedisClient()
    client.host = "10.255.255.1"  # 不可达地址，模拟 Redis 未启动
    client.port = 6379
    t0 = time.time()
    ok = client.ping()
    elapsed = time.time() - t0
    assert ok is False
    assert elapsed < 3.0, f"ping took {elapsed:.1f}s, should fail fast"


def test_redis_available_cached_after_failure(monkeypatch):
    client = RedisClient()
    calls = {"n": 0}

    def fake_ping():
        calls["n"] += 1
        client._available = False
        return False

    monkeypatch.setattr(client, "ping", fake_ping)
    assert client.available is False
    assert client.available is False
    assert calls["n"] == 1  # 只探测一次

    client.reset_availability()
    assert client.available is False
    assert calls["n"] == 2


def test_redis_available_true(monkeypatch):
    client = RedisClient()
    monkeypatch.setattr(client, "ping", lambda: True)
    assert client.available is True
