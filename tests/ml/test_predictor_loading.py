"""Predictor model management: load active, reuse in-memory, reload on new version, SHA check."""

import hashlib
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ml.features import build_matrix
from insightpipe.ml.predictor import ArtifactIntegrityError, ModelNotAvailableError, Predictor
from insightpipe.ml.train import fit_pipeline
from insightpipe.repositories.model_versions import ModelVersionRepository


def _tiny_pipeline():  # type: ignore[no-untyped-def]
    idx = pd.date_range("2026-01-01", periods=24 * 7 * 4, freq="h", tz="UTC")
    t = np.arange(len(idx))
    df = pd.DataFrame({"load_mwmed": 100.0 + 10.0 * np.sin(2 * np.pi * t / 24)}, index=idx)
    x, y = build_matrix(df)
    return fit_pipeline(x, y)


async def _register_artifact(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    *,
    subsystem: str = "SE",
    corrupt: bool = False,
) -> Path:
    pipeline = _tiny_pipeline()
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        version = await repo.next_version(subsystem)
        artifact = tmp_path / subsystem / f"v{version:04d}.joblib"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, artifact)
        sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if corrupt:
            artifact.write_bytes(artifact.read_bytes() + b"tampered")
        await repo.register(
            subsystem=subsystem,
            data_start=datetime(2026, 1, 1, tzinfo=UTC),
            data_end=datetime(2026, 1, 28, tzinfo=UTC),
            test_mae=Decimal("1"),
            test_rmse=Decimal("1"),
            test_mape=Decimal("0.01"),
            baseline_mae=Decimal("2"),
            metrics={},
            artifact_path=str(artifact),
            artifact_sha256=sha,
        )
        await session.commit()
    return artifact


async def test_raises_when_no_active_model(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    predictor = Predictor(session_factory)

    with pytest.raises(ModelNotAvailableError, match="SE"):
        await predictor.get_active_pipeline("SE")


async def test_loads_and_reuses_pipeline_for_same_version(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _register_artifact(session_factory, tmp_path)
    predictor = Predictor(session_factory)

    version1, pipeline1 = await predictor.get_active_pipeline("SE")
    version2, pipeline2 = await predictor.get_active_pipeline("SE")

    assert version1 == version2 == 1
    assert pipeline1 is pipeline2  # in-memory reuse, no second disk load


async def test_reloads_when_new_version_registered(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _register_artifact(session_factory, tmp_path)
    predictor = Predictor(session_factory)
    version1, _ = await predictor.get_active_pipeline("SE")

    await _register_artifact(session_factory, tmp_path)  # v2, now active
    version2, _ = await predictor.get_active_pipeline("SE")

    assert (version1, version2) == (1, 2)


async def test_sha_mismatch_raises_integrity_error(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _register_artifact(session_factory, tmp_path, corrupt=True)
    predictor = Predictor(session_factory)

    with pytest.raises(ArtifactIntegrityError, match="SE"):
        await predictor.get_active_pipeline("SE")


async def test_missing_artifact_raises_integrity_error(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    artifact = await _register_artifact(session_factory, tmp_path)
    artifact.unlink()
    predictor = Predictor(session_factory)

    with pytest.raises(ArtifactIntegrityError, match="missing or unreadable"):
        await predictor.get_active_pipeline("SE")
