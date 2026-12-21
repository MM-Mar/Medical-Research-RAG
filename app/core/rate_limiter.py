from __future__ import annotations
import time
from typing import Any

from app.core.exceptions import RateLimitedError
from app.infra.logger import logger


class TokenBucketRateLimiter:
    """令牌桶限流 —— 对标 Java FairDistributedRateLimiter。

    优先使用 Redis 实现分布式限流；Redis 不可用时降级为进程内令牌桶。
    """

    def __init__(
        self,
        redis_client: Any | None = None,
        key_prefix: str = "rl:",
        capacity: int = 100,
        refill_rate: float = 10.0,
    ) -> None:
        self.redis = redis_client
        self.prefix = key_prefix
        self.capacity = capacity
        self.refill_rate = refill_rate
        self._local: dict[str, tuple[float, float]] = {}

    def _local_acquire(self, key: str) -> bool:
        now = time.time()
        tokens, last = self._local.get(key, (float(self.capacity), now))
        tokens = min(self.capacity, tokens + (now - last) * self.refill_rate)
        if tokens >= 1:
            self._local[key] = (tokens - 1, now)
            return True
        self._local[key] = (tokens, now)
        return False

    async def acquire(self, user_id: str) -> bool:
        key = f"{self.prefix}{user_id}"
        if self.redis is not None:
            try:
                return await self._redis_acquire(key)
            except Exception as e:
                logger.debug(f"redis rate limiter fallback: {e}")
        return self._local_acquire(key)

    async def _redis_acquire(self, key: str) -> bool:
        now = time.time()
        pipe = self.redis.pipeline()
        pipe.hget(key, "tokens")
        pipe.hget(key, "last_refill")
        tokens_str, last_refill_str = await pipe.execute()

        # 注意：tokens 可能恰好为 0，需用 is None 判断是否首次，否则会被误重置为满桶
        tokens = float(tokens_str) if tokens_str is not None else float(self.capacity)
        last_refill = float(last_refill_str) if last_refill_str is not None else now
        tokens = min(self.capacity, tokens + (now - last_refill) * self.refill_rate)
        if tokens >= 1:
            pipe = self.redis.pipeline()
            pipe.hset(key, mapping={"tokens": tokens - 1, "last_refill": now})
            pipe.expire(key, 3600)
            await pipe.execute()
            return True
        return False

    async def check_or_raise(self, user_id: str) -> None:
        if not await self.acquire(user_id):
            raise RateLimitedError("请求过于频繁，请稍后再试")
