from __future__ import annotations

import pytest

from app.core.idempotent import clear_idempotency_store, idempotent
from app.core.rate_limiter import TokenBucketRateLimiter


def test_idempotent_caches_result():
    clear_idempotency_store()
    calls = {"n": 0}

    @idempotent(key_func=lambda x: str(x))
    def compute(x):
        calls["n"] += 1
        return x * 10

    assert compute(3) == 30
    assert compute(3) == 30
    assert calls["n"] == 1
    assert compute(4) == 40
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_rate_limiter_local_bucket():
    limiter = TokenBucketRateLimiter(capacity=2, refill_rate=0.0)
    assert await limiter.acquire("u1") is True
    assert await limiter.acquire("u1") is True
    assert await limiter.acquire("u1") is False
    # 不同用户互不影响
    assert await limiter.acquire("u2") is True


@pytest.mark.asyncio
async def test_rate_limiter_check_or_raise():
    from app.core.exceptions import RateLimitedError

    limiter = TokenBucketRateLimiter(capacity=1, refill_rate=0.0)
    await limiter.check_or_raise("u3")
    with pytest.raises(RateLimitedError):
        await limiter.check_or_raise("u3")
