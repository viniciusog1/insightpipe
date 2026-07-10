"""Train and evaluate one Ridge multi-output model per subsystem."""

import hashlib
import logging
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.core.db import session_scope
from insightpipe.ml.dataset import load_series
from insightpipe.ml.features import HORIZONS, build_matrix
from insightpipe.repositories.model_versions import ModelVersionRepository

logger = logging.getLogger(__name__)

TEST_WEEKS_DEFAULT = 8
MIN_WEEKS_OF_DATA = 26


def temporal_split(
    x: pd.DataFrame, y: pd.DataFrame, *, test_weeks: int = TEST_WEEKS_DEFAULT
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_rows = test_weeks * 7 * 24
    return x.iloc[:-test_rows], x.iloc[-test_rows:], y.iloc[:-test_rows], y.iloc[-test_rows:]


def fit_pipeline(x_train: pd.DataFrame, y_train: pd.DataFrame) -> Pipeline:
    pipeline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    pipeline.fit(x_train, y_train)
    return pipeline


def evaluate(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.DataFrame) -> dict[str, Any]:
    pred = pipeline.predict(x_test)
    err = np.asarray(y_test) - pred
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err) / np.abs(np.asarray(y_test)))),
        "mae_per_horizon": [float(m) for m in np.mean(np.abs(err), axis=0)],
    }


def naive_baseline_mae(df: pd.DataFrame, test_index: pd.DatetimeIndex) -> float:
    """Seasonal naive: predicted load at t+h is the observed load at t+h-24."""
    series = df["load_mwmed"]
    errors: list[float] = []
    for h in HORIZONS:
        actual = series.shift(-h).loc[test_index]
        naive = series.shift(24 - h).loc[test_index]
        errors.append(float(np.mean(np.abs(actual - naive))))
    return float(np.mean(errors))


class NotEnoughDataError(Exception):
    pass


@dataclass(frozen=True)
class TrainOutcome:
    subsystem: str
    version: int
    mae: float
    baseline_mae: float
    mape: float
    artifact_path: str

    @property
    def beats_baseline(self) -> bool:
        return self.mae < self.baseline_mae


async def train_subsystem(
    session_factory: async_sessionmaker[AsyncSession],
    subsystem: str,
    *,
    models_dir: Path = Path("models"),
    test_weeks: int = TEST_WEEKS_DEFAULT,
    activate: bool = True,
) -> TrainOutcome:
    df = await load_series(session_factory, subsystem)
    if len(df) < MIN_WEEKS_OF_DATA * 7 * 24:
        raise NotEnoughDataError(f"{subsystem}: {len(df)}h of data, need {MIN_WEEKS_OF_DATA} weeks")

    x, y = build_matrix(df)
    x_train, x_test, y_train, y_test = temporal_split(x, y, test_weeks=test_weeks)
    pipeline = fit_pipeline(x_train, y_train)
    metrics = evaluate(pipeline, x_test, y_test)
    baseline = naive_baseline_mae(df, cast(pd.DatetimeIndex, y_test.index))

    async with session_scope(session_factory) as session:
        repo = ModelVersionRepository(session)
        version = await repo.next_version(subsystem)

        artifact_dir = models_dir / subsystem
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_dir / f"v{version:04d}.joblib"
        joblib.dump(pipeline, artifact_path)  # dump -> hash -> insert, per spec
        sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

        await repo.register(
            subsystem=subsystem,
            data_start=df.index.min().to_pydatetime(),
            data_end=df.index.max().to_pydatetime(),
            test_mae=Decimal(f"{metrics['mae']:.3f}"),
            test_rmse=Decimal(f"{metrics['rmse']:.3f}"),
            test_mape=Decimal(f"{metrics['mape']:.5f}"),
            baseline_mae=Decimal(f"{baseline:.3f}"),
            metrics={"mae_per_horizon": metrics["mae_per_horizon"]},
            artifact_path=str(artifact_path),
            artifact_sha256=sha256,
            activate=activate,
        )

    outcome = TrainOutcome(
        subsystem=subsystem,
        version=version,
        mae=metrics["mae"],
        baseline_mae=baseline,
        mape=metrics["mape"],
        artifact_path=str(artifact_path),
    )
    logger.info(
        "%s v%d: MAE=%.1f baseline=%.1f MAPE=%.2f%%",
        subsystem,
        version,
        outcome.mae,
        baseline,
        outcome.mape * 100,
    )
    return outcome
