"""IngestionService: orchestrates client -> parser -> upsert and records runs."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.service import IngestionService
from insightpipe.models import IngestionStatus, IngestionTrigger, LoadMeasurement
from insightpipe.repositories.ingestion_runs import IngestionRunRepository

CSV_BODY = (
    "id_subsistema;nom_subsistema;din_instante;val_cargaenergiahomwmed\n"
    "N;NORTE;2026-01-01 00:00:00;7622.606\n"
    "SE;SUDESTE/CENTRO-OESTE;2026-01-01 00:00:00;41048.46\n"
    "SE;SUDESTE/CENTRO-OESTE;2026-01-01 01:00:00;41202.382\n"
    "SE;SUDESTE/CENTRO-OESTE;bogus;1.0\n"
)


def _service(
    session_factory: async_sessionmaker[AsyncSession], csv_body: str | Exception = CSV_BODY
) -> IngestionService:
    client = AsyncMock()
    if isinstance(csv_body, Exception):
        client.download_year_csv.side_effect = csv_body
    else:
        client.download_year_csv.return_value = csv_body
    return IngestionService(client=client, session_factory=session_factory)


async def _single_run(session_factory: async_sessionmaker[AsyncSession]):  # type: ignore[no-untyped-def]
    async with session_factory() as session:
        runs = await IngestionRunRepository(session).list_recent(limit=10)
    assert len(runs) == 1
    return runs[0]


async def test_ingest_year_upserts_and_records_success(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    service = _service(session_factory)

    await service.ingest_year(2026, trigger=IngestionTrigger.MANUAL)

    async with session_factory() as session:
        count = (await session.execute(select(func.count(LoadMeasurement.id)))).scalar_one()
    assert count == 3  # bogus row skipped, not fatal

    run = await _single_run(session_factory)
    assert run.status is IngestionStatus.SUCCESS
    assert run.trigger is IngestionTrigger.MANUAL
    assert run.rows_upserted == 3
    # 2026-01-01 00:00/01:00 Brasília == 03:00/04:00 UTC
    assert run.period_start == datetime(2026, 1, 1, 3, tzinfo=UTC)
    assert run.period_end == datetime(2026, 1, 1, 4, tzinfo=UTC)


async def test_ingest_year_records_failure_and_reraises(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    service = _service(session_factory, csv_body=RuntimeError("ONS is down"))

    with pytest.raises(RuntimeError, match="ONS is down"):
        await service.ingest_year(2026, trigger=IngestionTrigger.CRON)

    run = await _single_run(session_factory)
    assert run.status is IngestionStatus.FAILED
    assert run.error is not None and "ONS is down" in run.error
    assert run.finished_at is not None
