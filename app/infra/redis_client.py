from __future__ import annotations
from functools import lru_cache
import redis.asyncio as aioredis
import redis as sync_redis
from app.config import settings
from app.infra.logger import logger


class RedisClient:
    # Redis 未启动时必须快速失败，否则每次调用都会卡到系统 TCP 超时（Windows 上可达 20s+）
    CONNECT_TIMEOUT = 0.5
    SOCKET_TIMEOUT = 1.0

    def __init__(self) -> None:
        self.host = settings.redis.redis_host
        self.port = settings.redis.redis_port
        self.password = settings.redis.redis_password or None
        self.db = settings.redis.redis_db
        self._sync = None
        self._async = None
        self._available: bool | None = None

    def _ensure_sync(self):
        if self._sync is None:
            from redis.backoff import NoBackoff
            from redis.retry import Retry

            logger.info(f'Connecting Redis (sync): {self.host}:{self.port}/{self.db}')
            self._sync = sync_redis.Redis(
                host=self.host,
                port=self.port,
                password=self.password,
                db=self.db,
                decode_responses=True,
                socket_connect_timeout=self.CONNECT_TIMEOUT,
                socket_timeout=self.SOCKET_TIMEOUT,
                # redis-py 默认重试策略会退避重试多次（累计可达数秒），离线场景要显式禁用
                retry=Retry(NoBackoff(), 0),
            )
        return self._sync

    @property
    def available(self) -> bool:
        """带缓存的可用性探测：一次失败后直接短路，避免每次调用都等超时。"""
        if self._available is None:
            self._available = self.ping()
        return self._available

    def reset_availability(self) -> None:
        self._available = None

    def ping(self) -> bool:
        try:
            return bool(self._ensure_sync().ping())
        except Exception as e:
            logger.warning(f'Redis ping failed: {e}')
            self._available = False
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
