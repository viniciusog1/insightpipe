"""load_series: Postgres -> hourly DataFrame with gap handling."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.ml.dataset import load_series
from insightpipe.repositories.load_measurements import LoadMeasurementRepository

START = datetime(2026, 1, 1, tzinfo=UTC)


async def _seed(session_factory: async_sessionmaker[AsyncSession], hours: list[int]) -> None:
    records = [LoadRecord("SE", START + timedelta(hours=h), Decimal(f"{1000 + h}")) for h in hours]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()


async def test_loads_hourly_series_utc_float(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0, 1, 2])

    df = await load_series(session_factory, "SE")

    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert df["load_mwmed"].dtype == "float64"
    assert list(df["load_mwmed"]) == [1000.0, 1001.0, 1002.0]


async def test_interpolates_short_gaps_up_to_3h(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0, 1, 5])  # gap of 3 missing hours (2,3,4)

    df = await load_series(session_factory, "SE")

    assert len(df) == 6  # full hourly grid
    assert df["load_mwmed"].isna().sum() == 0  # 3h gap interpolated


async def test_leaves_long_gaps_as_nan(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0, 1, 6])  # gap of 4 missing hours (2..5)

    df = await load_series(session_factory, "SE")

    assert len(df) == 7
    assert df["load_mwmed"].isna().sum() == 4


async def test_filters_by_subsystem(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0])
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(
            [LoadRecord("N", START, Decimal("500"))]
        )
        await session.commit()

    df = await load_series(session_factory, "N")

    assert list(df["load_mwmed"]) == [500.0]
