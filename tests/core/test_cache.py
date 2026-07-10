"""PredictionCache: JSON roundtrip, TTL, graceful degradation when Redis is down."""

import pytest
from redis.asyncio import Redis

from insightpipe.core.cache import PredictionCache


async def test_get_returns_none_on_miss(redis_client: Redis) -> None:
    cache = PredictionCache(redis_client)

    assert await cache.get("pred:SE:v1:2026-01-01T00:00:00+00:00") is None


async def test_set_then_get_roundtrip_with_ttl(redis_client: Redis) -> None:
    cache = PredictionCache(redis_client)
    value = {"subsystem": "SE", "predictions": [1.0, 2.0]}

    await cache.set("pred:SE:v1:x", value, ttl=3600)

    assert await cache.get("pred:SE:v1:x") == value
    assert 0 < await redis_client.ttl("pred:SE:v1:x") <= 3600


async def test_degrades_gracefully_when_redis_unavailable() -> None:
    dead = Redis.from_url("redis://localhost:6399/0", socket_connect_timeout=0.2)
    cache = PredictionCache(dead)

    assert await cache.get("k") is None  # no exception
    await cache.set("k", {"a": 1})  # no exception
    await dead.aclose()


async def test_corrupt_entry_is_treated_as_miss(redis_client: Redis) -> None:
    await redis_client.set("pred:SE:v1:corrupt", "{not json")
    cache = PredictionCache(redis_client)

    assert await cache.get("pred:SE:v1:corrupt") is None


async def test_non_dict_entry_is_treated_as_miss(redis_client: Redis) -> None:
    await redis_client.set("pred:SE:v1:list", "[1, 2]")
    cache = PredictionCache(redis_client)

    assert await cache.get("pred:SE:v1:list") is None


async def test_unserializable_value_raises_programming_error(redis_client: Redis) -> None:
    cache = PredictionCache(redis_client)

    with pytest.raises(TypeError):
        await cache.set("k", {"bad": object()})
