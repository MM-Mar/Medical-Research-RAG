from __future__ import annotations

import pytest

from app.core.rate_limiter import TokenBucketRateLimiter


class _FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def hget(self, key, field):
        self.ops.append(("hget", key, field))
        return self

    def hset(self, key, mapping):
        self.ops.append(("hset", key, mapping))
        return self

    def expire(self, key, ttl):
        self.ops.append(("expire", key, ttl))
        return self

    async def execute(self):
        results = []
        for op in self.ops:
            if op[0] == "hget":
                results.append(self.redis.hget(op[1], op[2]))
            elif op[0] == "hset":
                self.redis.hset(op[1], op[2])
                results.append(1)
            else:
                results.append(1)
        self.ops = []
        return results


class _FakeRedis:
    def __init__(self):
        self.data: dict[str, dict] = {}

    def hget(self, key, field):
        return self.data.get(key, {}).get(field)

    def pipeline(self):
        return _FakePipeline(self)

    def hset(self, key, mapping):
        self.data.setdefault(key, {}).update(mapping)

    def expire(self, key, ttl):
        pass


@pytest.mark.asyncio
async def test_redis_rate_limiter_allows_and_blocks():
    limiter = TokenBucketRateLimiter(redis_client=_FakeRedis(), capacity=2, refill_rate=0.0)
    assert await limiter.acquire("u1") is True
    assert await limiter.acquire("u1") is True
    assert await limiter.acquire("u1") is False


@pytest.mark.asyncio
async def test_redis_failure_falls_back_to_local():
    class _Boom:
        def pipeline(self):
            raise RuntimeError("redis down")

    limiter = TokenBucketRateLimiter(redis_client=_Boom(), capacity=1, refill_rate=0.0)
    assert await limiter.acquire("u1") is True
    assert await limiter.acquire("u1") is False
