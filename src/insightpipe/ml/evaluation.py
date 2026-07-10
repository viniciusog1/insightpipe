"""Daily realized-error backtest of the active model (continuous evaluation)."""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast

import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.core.db import session_scope
from insightpipe.ml.dataset import load_series
from insightpipe.ml.features import build_features
from insightpipe.ml.predictor import ModelNotAvailableError, Predictor
from insightpipe.models import ModelEvaluation
from insightpipe.repositories.model_evaluations import ModelEvaluationRepository
from insightpipe.repositories.model_versions import ModelVersionRepository

logger = logging.getLogger(__name__)

SUBSYSTEMS = ("N", "NE", "S", "SE")
LOOKBACK_DAYS = 22  # 169h features + até 2 dias de alvo + folga


@dataclass(frozen=True)
class EvalMetrics:
    mae: float
    mape: float
    baseline_mae: float


def resolve_anchor(df: pd.DataFrame) -> pd.Timestamp | None:
    """Anchor = last hour of D-1, where D is the most recent UTC day such that both
    D (source of actuals) and D-1 (source of the naive baseline) are complete."""
    series = df["load_mwmed"]
    valid = series.dropna().index
    if valid.empty:
        return None
    day = cast(pd.Timestamp, valid.max()).normalize()  # day containing the last data point
    for _ in range(7):  # look back at most a week for a complete day pair
        day_hours = pd.date_range(day, periods=24, freq="h", tz="UTC")
        prev_hours = day_hours - pd.Timedelta(hours=24)
        if day_hours.isin(valid).all() and prev_hours.isin(valid).all():
            return day - pd.Timedelta(hours=1)  # last hour of D-1
        day = day - pd.Timedelta(days=1)
    return None


def evaluate_anchor(df: pd.DataFrame, pipeline: Any, anchor: pd.Timestamp) -> EvalMetrics:
    """Predict D (24h after anchor) using data up to anchor; compare with actuals.

    Callers should obtain `anchor` via resolve_anchor, which guarantees both the
    target day D (actuals) and the previous day D-1 (naive baseline) are complete.
    """
    history = df.loc[:anchor]
    x = build_features(history)
    if x.empty or x.index[-1] != anchor:
        raise ValueError(f"insufficient history to build features at {anchor}")

    predicted = pipeline.predict(x.tail(1))[0]
    target_index = pd.date_range(anchor + pd.Timedelta(hours=1), periods=24, freq="h", tz="UTC")
    actual = df["load_mwmed"].loc[target_index].to_numpy()
    naive = df["load_mwmed"].loc[target_index - pd.Timedelta(hours=24)].to_numpy()

    err = np.abs(actual - np.asarray(predicted))
    return EvalMetrics(
        mae=float(err.mean()),
        mape=float((err / np.abs(actual)).mean()),
        baseline_mae=float(np.abs(actual - naive).mean()),
    )


async def evaluate_subsystem(
    session_factory: async_sessionmaker[AsyncSession],
    subsystem: str,
    *,
    drift_factor: float,
) -> ModelEvaluation | None:
    predictor = Predictor(session_factory)
    try:
        version, pipeline = await predictor.get_active_pipeline(subsystem)
    except ModelNotAvailableError:
        logger.info("evaluation skipped for %s: no usable active model", subsystem)
        return None

    start = datetime.now(UTC) - timedelta(days=LOOKBACK_DAYS)
    df = await load_series(session_factory, subsystem, start=start)
    if df.empty:
        logger.info("evaluation skipped for %s: no data", subsystem)
        return None

    anchor = resolve_anchor(df)
    if anchor is None:
        logger.info("evaluation skipped for %s: no complete day", subsystem)
        return None

    try:
        metrics = evaluate_anchor(df, pipeline, anchor)
    except ValueError as exc:
        logger.info("evaluation skipped for %s: %s", subsystem, exc)
        return None

    async with session_factory() as session:
        active = await ModelVersionRepository(session).latest_active(subsystem)
    assert active is not None  # get_active_pipeline succeeded above
    is_drift = metrics.mae > drift_factor * float(active.test_mae)
    if is_drift:
        logger.warning(
            "DRIFT %s: realized MAE %.1f > %.1fx test MAE %.1f",
            subsystem,
            metrics.mae,
            drift_factor,
            float(active.test_mae),
        )

    target_date = (anchor + pd.Timedelta(hours=1)).date()
    async with session_scope(session_factory) as session:
        await ModelEvaluationRepository(session).upsert(
            subsystem=subsystem,
            model_version=version,
            target_date=target_date,
            mae=Decimal(f"{metrics.mae:.3f}"),
            mape=Decimal(f"{metrics.mape:.5f}"),
            baseline_mae=Decimal(f"{metrics.baseline_mae:.3f}"),
            is_drift=is_drift,
        )
    async with session_factory() as session:
        return await ModelEvaluationRepository(session).latest(subsystem)


async def evaluate_all(
    session_factory: async_sessionmaker[AsyncSession], *, drift_factor: float
) -> list[ModelEvaluation]:
    results: list[ModelEvaluation] = []
    for subsystem in SUBSYSTEMS:
        try:
            evaluation = await evaluate_subsystem(
                session_factory, subsystem, drift_factor=drift_factor
            )
        except Exception:
            logger.exception("evaluation failed for %s, continuing", subsystem)
            continue
        if evaluation is not None:
            results.append(evaluation)
    return results
