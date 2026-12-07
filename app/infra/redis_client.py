from __future__ import annotations
from functools import lru_cache
import redis.asyncio as aioredis
import redis as sync_redis
from app.config import settings
from app.infra.logger import logger


class RedisClient:
    def __init__(self) -> None:
        self.host = settings.redis.redis_host
        self.port = settings.redis.redis_port
        self.password = settings.redis.redis_password or None
        self.db = settings.redis.redis_db
        self._sync = None
        self._async = None

    def _ensure_sync(self):
        if self._sync is None:
            logger.info(f'Connecting Redis (sync): {self.host}:{self.port}/{self.db}')
            self._sync = sync_redis.Redis(host=self.host, port=self.port, password=self.password, db=self.db, decode_responses=True)
        return self._sync

    def ping(self) -> bool:
        try:
            return bool(self._ensure_sync().ping())
        except Exception as e:
            logger.warning(f'Redis ping failed: {e}')
            return False

    def get(self, key: str):
        return self._ensure_sync().get(key)

    def set(self, key: str, value, ex=None):
        self._ensure_sync().set(key, str(value), ex=ex)

    def delete(self, key: str):
        self._ensure_sync().delete(key)


@lru_cache(maxsize=1)
def get_redis() -> RedisClient:
    return RedisClient()
