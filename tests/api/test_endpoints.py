"""Contract tests for the Fase 1 API, against real Postgres."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
from asgi_lifespan import LifespanManager
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from insightpipe.api.app import create_app
from insightpipe.ingestion.parser import LoadRecord
from insightpipe.models import IngestionTrigger
from insightpipe.repositories.ingestion_runs import IngestionRunRepository
from insightpipe.repositories.load_measurements import LoadMeasurementRepository


@pytest.fixture
async def api_client(
    engine: AsyncEngine, test_database_url: str
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(database_url=test_database_url)
    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://test"
        ) as client,
    ):
        yield client


async def _seed(session_factory: async_sessionmaker[AsyncSession]) -> None:
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(
            [
                LoadRecord("SE", datetime(2026, 1, 1, 3, tzinfo=UTC), Decimal("41048.46")),
                LoadRecord("SE", datetime(2026, 1, 1, 4, tzinfo=UTC), Decimal("41202.38")),
                LoadRecord("N", datetime(2026, 1, 1, 3, tzinfo=UTC), Decimal("7622.61")),
            ]
        )
        runs = IngestionRunRepository(session)
        run = await runs.start(IngestionTrigger.MANUAL)
        await session.flush()
        await runs.finish_success(run.id, rows_upserted=3)
        await session.commit()


async def test_health_reports_ok_and_database(api_client: httpx.AsyncClient) -> None:
    response = await api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": True}


async def test_ingestion_status_returns_last_run_and_freshness(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory)

    response = await api_client.get("/ingestion/status")

    assert response.status_code == 200
    body = response.json()
    assert body["last_run"]["status"] == "success"
    assert body["last_run"]["rows_upserted"] == 3
    assert body["freshness"] == {
        "SE": "2026-01-01T04:00:00Z",
        "N": "2026-01-01T03:00:00Z",
    }


async def test_ingestion_status_with_empty_database(api_client: httpx.AsyncClient) -> None:
    response = await api_client.get("/ingestion/status")

    assert response.status_code == 200
    assert response.json() == {"last_run": None, "freshness": {}}


async def test_ingestion_runs_lists_recent(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory)

    response = await api_client.get("/ingestion/runs", params={"limit": 5})

    assert response.status_code == 200
    runs = response.json()
    assert len(runs) == 1
    assert runs[0]["trigger"] == "manual"
    assert runs[0]["status"] == "success"
