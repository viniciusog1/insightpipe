"""IngestionRunRepository: run lifecycle + listing, against real Postgres."""

from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.models import IngestionStatus, IngestionTrigger
from insightpipe.repositories.ingestion_runs import IngestionRunRepository


async def test_run_lifecycle_success(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        run = await repo.start(IngestionTrigger.CRON)
        await session.commit()
        run_id = run.id

    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        await repo.finish_success(
            run_id,
            rows_upserted=42,
            period_start=datetime(2026, 1, 1, tzinfo=UTC),
            period_end=datetime(2026, 1, 2, tzinfo=UTC),
        )
        await session.commit()

    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        runs = await repo.list_recent(limit=5)

    assert len(runs) == 1
    assert runs[0].status is IngestionStatus.SUCCESS
    assert runs[0].rows_upserted == 42
    assert runs[0].finished_at is not None


async def test_run_lifecycle_failure_records_error(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        run = await repo.start(IngestionTrigger.BACKFILL)
        await session.commit()
        run_id = run.id

    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        await repo.finish_failure(run_id, error="boom")
        await session.commit()

    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        runs = await repo.list_recent(limit=5)

    assert runs[0].status is IngestionStatus.FAILED
    assert runs[0].error == "boom"


async def test_list_recent_orders_newest_first_and_limits(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        for _ in range(3):
            await repo.start(IngestionTrigger.MANUAL)
        await session.commit()

    async with session_factory() as session:
        repo = IngestionRunRepository(session)
        runs = await repo.list_recent(limit=2)

    assert len(runs) == 2
    assert runs[0].id > runs[1].id
