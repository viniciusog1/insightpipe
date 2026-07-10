"""evaluate_anchor (pure) + evaluate_subsystem job against Postgres."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.ml.evaluation import evaluate_anchor, evaluate_subsystem, resolve_anchor
from insightpipe.ml.features import build_matrix
from insightpipe.ml.train import fit_pipeline
from insightpipe.repositories.load_measurements import LoadMeasurementRepository
from insightpipe.repositories.model_evaluations import ModelEvaluationRepository
from tests.ml.test_predictor_loading import _register_artifact


def _sine_df(hours: int, end: datetime) -> pd.DataFrame:
    idx = pd.date_range(end=end, periods=hours, freq="h", tz="UTC")
    t = np.arange(hours)
    return pd.DataFrame({"load_mwmed": 100.0 + 10.0 * np.sin(2 * np.pi * t / 24)}, index=idx)


def test_resolve_anchor_picks_last_complete_utc_day() -> None:
    # series ends mid-day 2026-07-09 10:00 -> last complete day is 2026-07-08
    end = datetime(2026, 7, 9, 10, tzinfo=UTC)
    df = _sine_df(24 * 20, end)

    anchor = resolve_anchor(df)

    assert anchor == pd.Timestamp("2026-07-07 23:00", tz="UTC")


def test_resolve_anchor_falls_back_when_target_day_incomplete() -> None:
    end = datetime(2026, 7, 9, 10, tzinfo=UTC)
    df = _sine_df(24 * 20, end)
    # punch a hole in the would-be target day (2026-07-08 05:00)
    df.loc[pd.Timestamp("2026-07-08 05:00", tz="UTC"), "load_mwmed"] = float("nan")

    anchor = resolve_anchor(df)

    # falls back to previous complete day (target 2026-07-07, anchor 07-06 23:00)
    assert anchor == pd.Timestamp("2026-07-06 23:00", tz="UTC")


def test_resolve_anchor_falls_back_when_previous_day_incomplete() -> None:
    """Target day D can be complete, but if D-1 (the naive-baseline source) has a
    gap, resolve_anchor must still fall back rather than return an anchor whose
    baseline data is missing."""
    end = datetime(2026, 7, 9, 10, tzinfo=UTC)
    df = _sine_df(24 * 20, end)
    # D=2026-07-08 is fully complete, but D-1=2026-07-07 (feeds the naive baseline
    # for D) has a hole at 05:00.
    df.loc[pd.Timestamp("2026-07-07 05:00", tz="UTC"), "load_mwmed"] = float("nan")

    anchor = resolve_anchor(df)

    # D=2026-07-07 is itself incomplete (the hole), so it's skipped too; falls back
    # to D=2026-07-06 (D-1=2026-07-05 is complete) -> anchor is 2026-07-05 23:00.
    assert anchor == pd.Timestamp("2026-07-05 23:00", tz="UTC")


def test_resolve_anchor_none_when_every_recent_day_has_a_gap() -> None:
    end = datetime(2026, 7, 9, 23, tzinfo=UTC)
    df = _sine_df(24 * 9, end)
    last_day = pd.Timestamp(end).normalize()
    for offset in range(9):
        day = last_day - pd.Timedelta(days=offset)
        df.loc[day + pd.Timedelta(hours=5), "load_mwmed"] = float("nan")

    anchor = resolve_anchor(df)

    assert anchor is None


def test_evaluate_anchor_computes_errors_for_target_day() -> None:
    end = datetime(2026, 7, 8, 23, tzinfo=UTC)
    df = _sine_df(24 * 30, end)
    x, y = build_matrix(df)
    pipeline = fit_pipeline(x, y)
    anchor = pd.Timestamp("2026-07-07 23:00", tz="UTC")

    metrics = evaluate_anchor(df, pipeline, anchor)

    assert metrics.mae < 5.0  # model fits a clean sinusoid well
    assert 0 <= metrics.mape < 0.10
    assert metrics.baseline_mae >= 0.0


def test_evaluate_anchor_raises_when_history_insufficient() -> None:
    anchor = pd.Timestamp("2026-07-07 23:00", tz="UTC")
    # only 100h of history up to the anchor: no row can have a complete lag_168h
    # feature (needs 168 preceding hours), so build_features drops every row.
    df = _sine_df(100, anchor.to_pydatetime())

    with pytest.raises(ValueError, match="insufficient history"):
        evaluate_anchor(df, None, anchor)


async def test_evaluate_subsystem_writes_row_with_drift_flag(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    now_hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    df = _sine_df(24 * 21, now_hour)
    records = [
        LoadRecord("SE", ts.to_pydatetime(), Decimal(f"{v:.3f}"))
        for ts, v in df["load_mwmed"].items()
    ]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()
    await _register_artifact(session_factory, tmp_path)

    evaluation = await evaluate_subsystem(session_factory, "SE", drift_factor=1.5)

    assert evaluation is not None
    async with session_factory() as session:
        stored = await ModelEvaluationRepository(session).latest("SE")
    assert stored is not None
    assert stored.model_version == 1
    assert stored.mae >= 0


async def test_evaluate_subsystem_flags_drift_when_model_badly_mispredicts(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    # _register_artifact trains the active model on a ~100+-10 sinusoid and
    # registers it with test_mae=Decimal("1"). Seed the actual series at a
    # different level (~300+-10) so the active model's predictions (~100) are
    # wildly off from reality (~300) -> realized MAE (~200) >> 1.5x test_mae (1.5).
    now_hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    off_level_df = _sine_df(24 * 21, now_hour)
    off_level_df["load_mwmed"] += 200.0
    records = [
        LoadRecord("SE", ts.to_pydatetime(), Decimal(f"{v:.3f}"))
        for ts, v in off_level_df["load_mwmed"].items()
    ]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()
    await _register_artifact(session_factory, tmp_path)

    evaluation = await evaluate_subsystem(session_factory, "SE", drift_factor=1.5)

    assert evaluation is not None
    assert evaluation.is_drift is True
    async with session_factory() as session:
        stored = await ModelEvaluationRepository(session).latest("SE")
    assert stored is not None
    assert stored.is_drift is True


async def test_evaluate_subsystem_returns_none_without_data(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _register_artifact(session_factory, tmp_path)

    assert await evaluate_subsystem(session_factory, "SE", drift_factor=1.5) is None


async def test_evaluate_subsystem_returns_none_without_active_model(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Data is seeded, but no model artifact is registered: get_active_pipeline
    # raises ModelNotAvailableError, which evaluate_subsystem must translate to
    # a plain None (skip), not propagate.
    now_hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    df = _sine_df(24 * 21, now_hour)
    records = [
        LoadRecord("SE", ts.to_pydatetime(), Decimal(f"{v:.3f}"))
        for ts, v in df["load_mwmed"].items()
    ]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()

    assert await evaluate_subsystem(session_factory, "SE", drift_factor=1.5) is None
