import os
from collections.abc import AsyncIterator

import pytest
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.models import Base

# Dedicated variable so tests can never point at (and wipe) the dev database.
TEST_DATABASE_URL = os.environ.get(
    "INSIGHTPIPE_TEST_DATABASE_URL",
    "postgresql+asyncpg://insightpipe:insightpipe@localhost:5433/insightpipe_test",
)

# Dedicated Redis database (15) so tests never touch the ARQ broker db.
TEST_REDIS_URL = os.environ.get("INSIGHTPIPE_TEST_REDIS_URL", "redis://localhost:6380/15")


@pytest.fixture
async def redis_client() -> AsyncIterator[Redis]:
    client = Redis.from_url(TEST_REDIS_URL)
    await client.flushdb()
    yield client
    await client.aclose()


@pytest.fixture
def test_database_url() -> str:
    return TEST_DATABASE_URL


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    engine = create_engine(TEST_DATABASE_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
def session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return create_session_factory(engine)
