from __future__ import annotations
import json
from typing import Any
from app.infra.redis_client import get_redis
from app.infra.logger import logger


class RedisCache:
    """Redis 缓存层 —— 对话上下文 / Guard 结果 / RAG 查询结果"""

    SESSION_TTL = 3600
    GUARD_TTL = 1800
    RAG_RESULT_TTL = 600

    def __init__(self) -> None:
        self._redis = None

    @property
    def redis(self):
        if self._redis is None:
            self._redis = get_redis()
        return self._redis

    def _key(self, prefix: str, *parts: str) -> str:
        return f'med-rag:{prefix}:{":".join(str(p) for p in parts)}'

    def cache_guard(self, question: str, decision: str) -> None:
        try:
            key = self._key('guard', question)
            self.redis.setex(key, self.GUARD_TTL, json.dumps({'decision': decision}))
        except Exception as e:
            logger.debug(f'guard cache miss: {e}')

    def get_guard(self, question: str) -> str | None:
        try:
            key = self._key('guard', question)
            val = self.redis.get(key)
            if val:
                return json.loads(val).get('decision')
        except Exception as e:
            logger.debug(f'guard cache get failed: {e}')
        return None

    def cache_rag_result(self, question: str, result: dict[str, Any]) -> None:
        try:
            key = self._key('rag', question)
            self.redis.setex(key, self.RAG_RESULT_TTL, json.dumps(result, default=str, ensure_ascii=False))
        except Exception as e:
            logger.debug(f'rag cache miss: {e}')

    def get_rag_result(self, question: str) -> dict[str, Any] | None:
        try:
            key = self._key('rag', question)
            val = self.redis.get(key)
            if val:
                return json.loads(val)
        except Exception as e:
            logger.debug(f'rag cache get failed: {e}')
        return None

    def cache_session(self, thread_id: str, state: dict[str, Any]) -> None:
        try:
            key = self._key('session', thread_id)
            self.redis.setex(key, self.SESSION_TTL, json.dumps(state, default=str, ensure_ascii=False))
        except Exception as e:
            logger.debug(f'session cache miss: {e}')

    def get_session(self, thread_id: str) -> dict[str, Any] | None:
        try:
            key = self._key('session', thread_id)
            val = self.redis.get(key)
            if val:
                return json.loads(val)
        except Exception as e:
            logger.debug(f'session cache get failed: {e}')
        return None


_cache: RedisCache | None = None


def get_cache() -> RedisCache:
    global _cache
    if _cache is None:
        _cache = RedisCache()
    return _cache
