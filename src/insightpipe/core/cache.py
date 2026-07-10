"""Redis-backed prediction cache. Cache failures must never break predictions."""

import json
import logging
from typing import Any

from redis.asyncio import Redis

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 3600


class PredictionCache:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await self._redis.get(key)
        except Exception:
            logger.warning("prediction cache unavailable on get(%s)", key, exc_info=True)
            return None
        if raw is None:
            return None
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("corrupt prediction cache entry at %s, treating as miss", key)
            return None
        if not isinstance(value, dict):
            logger.warning("non-dict prediction cache entry at %s, treating as miss", key)
            return None
        return value

    async def set(self, key: str, value: dict[str, Any], ttl: int = DEFAULT_TTL_SECONDS) -> None:
        payload = json.dumps(value)  # serialization errors are bugs: let them raise
        try:
            await self._redis.set(key, payload, ex=ttl)
        except Exception:
            logger.warning("prediction cache unavailable on set(%s)", key, exc_info=True)
