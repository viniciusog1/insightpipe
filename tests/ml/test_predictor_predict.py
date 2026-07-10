"""Predictor.predict: 24h curve anchored at the latest complete-feature hour."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.ml.predictor import NoDataError, Predictor
from insightpipe.repositories.load_measurements import LoadMeasurementRepository
from tests.ml.test_predictor_loading import _register_artifact  # reuse helper


def _now_hour() -> datetime:
    return datetime.now(UTC).replace(minute=0, second=0, microsecond=0)


async def _seed_recent(
    session_factory: async_sessionmaker[AsyncSession], *, hours: int = 24 * 14
) -> datetime:
    """Synthetic sinusoid ending at the current hour; returns the last timestamp."""
    end = _now_hour()
    start = end - timedelta(hours=hours - 1)
    records = [
        LoadRecord(
            "SE",
            start + timedelta(hours=i),
            Decimal(f"{100.0 + 10.0 * np.sin(2 * np.pi * i / 24):.3f}"),
        )
        for i in range(hours)
    ]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()
    return end


async def test_predicts_24_values_anchored_at_latest_data(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    last = await _seed_recent(session_factory)
    await _register_artifact(session_factory, tmp_path)
    predictor = Predictor(session_factory)

    result = await predictor.predict("SE")

    assert result.subsystem == "SE"
    assert result.model_version == 1
    assert result.base_time == last
    assert len(result.values) == 24
    assert all(isinstance(v, float) for v in result.values)
    # sane range for the synthetic series (sinusoid around 100 ± 10)
    assert all(50.0 < v < 150.0 for v in result.values)


async def test_raises_no_data_when_series_empty(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _register_artifact(session_factory, tmp_path)
    predictor = Predictor(session_factory)

    with pytest.raises(NoDataError, match="SE"):
        await predictor.predict("SE")


async def test_raises_no_data_when_history_too_short_for_features(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    # non-empty series, but < 169h of history: every feature row has NaN lags
    await _seed_recent(session_factory, hours=48)
    await _register_artifact(session_factory, tmp_path)
    predictor = Predictor(session_factory)

    with pytest.raises(NoDataError, match="SE"):
        await predictor.predict("SE")
