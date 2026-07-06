"""train_subsystem: end-to-end against test Postgres, artifact + registry row."""

import hashlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.ml.train import NotEnoughDataError, train_subsystem
from insightpipe.repositories.load_measurements import LoadMeasurementRepository
from insightpipe.repositories.model_versions import ModelVersionRepository


async def _seed_synthetic(
    session_factory: async_sessionmaker[AsyncSession], *, weeks: int = 30
) -> None:
    hours = weeks * 7 * 24
    start = datetime(2025, 1, 1, tzinfo=UTC)
    t = np.arange(hours)
    load = 40_000 + 5_000 * np.sin(2 * np.pi * t / 24) + 2_000 * np.sin(2 * np.pi * t / 168)
    records = [
        LoadRecord("SE", start + timedelta(hours=int(i)), Decimal(f"{load[i]:.3f}"))
        for i in range(hours)
    ]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()


async def test_trains_saves_artifact_and_registers(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _seed_synthetic(session_factory)

    outcome = await train_subsystem(session_factory, "SE", models_dir=tmp_path, test_weeks=8)

    assert outcome.beats_baseline
    artifact = Path(outcome.artifact_path)
    assert artifact.exists()  # noqa: ASYNC240
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()  # noqa: ASYNC240

    async with session_factory() as session:
        registered = await ModelVersionRepository(session).latest_active("SE")
    assert registered is not None
    assert registered.version == 1
    assert registered.artifact_sha256 == digest
    assert float(registered.test_mae) < float(registered.baseline_mae)
    assert registered.metrics["mae_per_horizon"]


async def test_raises_when_not_enough_data(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _seed_synthetic(session_factory, weeks=10)

    with pytest.raises(NotEnoughDataError, match="SE"):
        await train_subsystem(session_factory, "SE", models_dir=tmp_path)
