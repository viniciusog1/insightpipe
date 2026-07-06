"""Training core: temporal split, metrics vs naive baseline, artifact round-trip."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from insightpipe.ml.features import build_matrix
from insightpipe.ml.train import evaluate, fit_pipeline, naive_baseline_mae, temporal_split


def _synthetic(hours: int = 24 * 7 * 30) -> pd.DataFrame:
    """Daily + weekly sinusoid with trend and mild noise."""
    idx = pd.date_range("2025-01-01", periods=hours, freq="h", tz="UTC")
    t = np.arange(hours)
    load = (
        40_000
        + 5_000 * np.sin(2 * np.pi * t / 24)
        + 2_000 * np.sin(2 * np.pi * t / (24 * 7))
        + 0.5 * t
        + np.random.default_rng(42).normal(0, 300, hours)
    )
    return pd.DataFrame({"load_mwmed": load}, index=idx)


def test_temporal_split_keeps_order_and_sizes() -> None:
    x, y = build_matrix(_synthetic())

    x_train, x_test, _y_train, _y_test = temporal_split(x, y, test_weeks=8)

    assert x_train.index.max() < x_test.index.min()  # no shuffle, no overlap
    assert len(x_test) == 24 * 7 * 8
    assert len(x_train) + len(x_test) == len(x)


def test_ridge_beats_naive_baseline_on_synthetic_series() -> None:
    df = _synthetic()
    x, y = build_matrix(df)
    x_train, x_test, y_train, y_test = temporal_split(x, y, test_weeks=8)

    pipeline = fit_pipeline(x_train, y_train)
    metrics = evaluate(pipeline, x_test, y_test)
    baseline = naive_baseline_mae(df, y_test.index)

    assert metrics["mae"] < baseline
    assert 0 < metrics["mape"] < 0.10
    assert len(metrics["mae_per_horizon"]) == 24


def test_artifact_roundtrip(tmp_path: Path) -> None:
    x, y = build_matrix(_synthetic(hours=24 * 7 * 10))
    pipeline = fit_pipeline(x, y)

    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    loaded = joblib.load(path)

    np.testing.assert_allclose(loaded.predict(x.head(2)), pipeline.predict(x.head(2)))
