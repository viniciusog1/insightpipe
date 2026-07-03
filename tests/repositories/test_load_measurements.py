"""LoadMeasurementRepository: idempotent bulk upsert + freshness, against real Postgres."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.models import LoadMeasurement
from insightpipe.repositories.load_measurements import LoadMeasurementRepository


def _record(subsystem: str = "SE", hour: int = 0, load: str = "41048.46") -> LoadRecord:
    return LoadRecord(
        subsystem=subsystem,
        measured_at=datetime(2026, 1, 1, hour, tzinfo=UTC),
        load_mwmed=Decimal(load),
    )


async def _count(session_factory: async_sessionmaker[AsyncSession]) -> int:
    async with session_factory() as session:
        return (await session.execute(select(func.count(LoadMeasurement.id)))).scalar_one()


async def test_upsert_inserts_new_rows(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = LoadMeasurementRepository(session)
        upserted = await repo.upsert_many([_record("SE"), _record("S", load="11137.5")])
        await session.commit()

    assert upserted == 2
    assert await _count(session_factory) == 2


async def test_upsert_is_idempotent_and_updates_load(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = LoadMeasurementRepository(session)
        await repo.upsert_many([_record("SE", load="100.0")])
        await session.commit()

    # Same (subsystem, measured_at), revised value — ONS revises data retroactively.
    async with session_factory() as session:
        repo = LoadMeasurementRepository(session)
        await repo.upsert_many([_record("SE", load="200.5")])
        await session.commit()

    assert await _count(session_factory) == 1
    async with session_factory() as session:
        row = (await session.execute(select(LoadMeasurement))).scalar_one()
        assert row.load_mwmed == Decimal("200.500")


async def test_latest_measured_at_per_subsystem(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = LoadMeasurementRepository(session)
        await repo.upsert_many([_record("SE", hour=0), _record("SE", hour=5), _record("N", hour=2)])
        await session.commit()

    async with session_factory() as session:
        repo = LoadMeasurementRepository(session)
        freshness = await repo.latest_measured_at()

    assert freshness == {
        "SE": datetime(2026, 1, 1, 5, tzinfo=UTC),
        "N": datetime(2026, 1, 1, 2, tzinfo=UTC),
    }


async def test_upsert_empty_list_is_noop(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = LoadMeasurementRepository(session)
        assert await repo.upsert_many([]) == 0


async def test_upsert_handles_more_rows_than_asyncpg_param_limit(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # 3 params/row and asyncpg caps at 32767 params: >10922 rows must be chunked.
    records = [
        LoadRecord(
            subsystem="SE",
            measured_at=datetime(2020, 1, 1, tzinfo=UTC) + timedelta(hours=i),
            load_mwmed=Decimal("1.0"),
        )
        for i in range(11000)
    ]

    async with session_factory() as session:
        repo = LoadMeasurementRepository(session)
        upserted = await repo.upsert_many(records)
        await session.commit()

    assert upserted == 11000
    assert await _count(session_factory) == 11000
