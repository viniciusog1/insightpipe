"""Train and evaluate one Ridge multi-output model per subsystem."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from insightpipe.ml.features import HORIZONS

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
