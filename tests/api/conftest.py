from collections.abc import AsyncIterator

import httpx
import pytest
from asgi_lifespan import LifespanManager
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine

from insightpipe.api.app import create_app
from tests.conftest import TEST_REDIS_URL


@pytest.fixture
async def api_client(
    engine: AsyncEngine, test_database_url: str, redis_client: Redis
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(database_url=test_database_url, redis_url=TEST_REDIS_URL)
    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://test"
        ) as client,
    ):
        yield client
