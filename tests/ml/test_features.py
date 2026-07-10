"""Feature engineering: pure, deterministic, leak-free."""

import numpy as np
import pandas as pd

from insightpipe.ml.features import (
    FEATURE_COLUMNS,
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_features,
    build_matrix,
    make_targets,
)


def _series(hours: int = 400, start: str = "2026-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({"load_mwmed": np.arange(hours, dtype="float64")}, index=idx)


def test_lag_features_shift_backwards() -> None:
    df = add_lag_features(_series())

    assert df["lag_0h"].iloc[5] == df["load_mwmed"].iloc[5]
    assert df["lag_1h"].iloc[5] == df["load_mwmed"].iloc[4]
    assert df["lag_23h"].iloc[23] == df["load_mwmed"].iloc[0]
    assert df["lag_24h"].iloc[24] == df["load_mwmed"].iloc[0]
    assert df["lag_168h"].iloc[168] == df["load_mwmed"].iloc[0]
    assert np.isnan(df["lag_24h"].iloc[0])


def test_rolling_features_use_only_past() -> None:
    df = add_rolling_features(_series())

    # rolling mean at t uses t-1..t-24 (shift(1) first): for arange, mean of 0..23 = 11.5
    assert df["rolling_mean_24h"].iloc[24] == 11.5
    assert np.isnan(df["rolling_mean_24h"].iloc[23])  # window not full yet


def test_calendar_features_in_local_time() -> None:
    # 2026-01-01 03:00 UTC == midnight in Brasília; New Year's Day is a holiday
    df = add_calendar_features(_series(start="2026-01-01 03:00"))

    assert df["hour_sin"].iloc[0] == np.sin(0.0)
    assert df["hour_cos"].iloc[0] == np.cos(0.0)
    assert df["is_holiday"].iloc[0] == 1.0
    assert df["dayofweek"].iloc[0] == 3.0  # 2026-01-01 is a Thursday


def test_targets_are_future_values() -> None:
    targets = make_targets(_series())

    assert targets["t_plus_1"].iloc[0] == 1.0
    assert targets["t_plus_24"].iloc[0] == 24.0
    assert np.isnan(targets["t_plus_24"].iloc[-1])


def test_build_matrix_aligns_and_drops_nan() -> None:
    x, y = build_matrix(_series())

    assert list(x.columns) == list(FEATURE_COLUMNS)
    assert y.shape[1] == 24
    assert len(x) == len(y)
    assert not x.isna().any().any()
    assert not y.isna().any().any()
    # earliest usable row needs 168h of history + rolling window
    assert x.index[0] >= pd.Timestamp("2026-01-08", tz="UTC")
    # temporal split downstream relies on chronological row order
    assert x.index.is_monotonic_increasing
    assert x.index.equals(y.index)


def test_build_features_keeps_rows_without_future_targets() -> None:
    df = _series()  # 400h
    x = build_features(df)

    # build_matrix loses the last 24 rows (NaN targets); build_features must not.
    assert x.index[-1] == df.index[-1]
    assert list(x.columns) == list(FEATURE_COLUMNS)
    assert not x.isna().any().any()

    x_m, _y_m = build_matrix(df)
    assert x_m.index[-1] == df.index[-1 - 24]  # unchanged training behavior
