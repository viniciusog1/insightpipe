"""Pure feature engineering: DataFrame in -> DataFrame out, no leakage."""

from typing import cast

import holidays
import numpy as np
import pandas as pd

LAGS = (*range(24), 24, 48, 168)
ROLLING_WINDOWS = (24, 168)
HORIZONS = tuple(range(1, 25))

FEATURE_COLUMNS = (
    *(f"lag_{lag}h" for lag in LAGS),
    *(f"rolling_mean_{w}h" for w in ROLLING_WINDOWS),
    *(f"rolling_std_{w}h" for w in ROLLING_WINDOWS),
    "hour_sin",
    "hour_cos",
    "dayofweek",
    "month",
    "is_holiday",
)
TARGET_COLUMNS = tuple(f"t_plus_{h}" for h in HORIZONS)

_BR_HOLIDAYS = holidays.country_holidays("BR")


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for lag in LAGS:
        out[f"lag_{lag}h"] = out["load_mwmed"].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    past = out["load_mwmed"].shift(1)  # exclude current hour: only strictly-past data
    for window in ROLLING_WINDOWS:
        out[f"rolling_mean_{window}h"] = past.rolling(window).mean()
        out[f"rolling_std_{window}h"] = past.rolling(window).std()
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    local = cast(pd.DatetimeIndex, out.index).tz_convert("America/Sao_Paulo")
    hour = local.hour.to_numpy(dtype="float64")
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dayofweek"] = local.dayofweek.to_numpy(dtype="float64")
    out["month"] = local.month.to_numpy(dtype="float64")
    out["is_holiday"] = np.array([1.0 if d in _BR_HOLIDAYS else 0.0 for d in local.date])
    return out


def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {f"t_plus_{h}": df["load_mwmed"].shift(-h) for h in HORIZONS}, index=df.index
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix X for every hour with complete history (no target needed)."""
    features = add_calendar_features(add_rolling_features(add_lag_features(df)))
    x = features[list(FEATURE_COLUMNS)]
    return x.dropna()


def build_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligned (X, Y) with all NaN rows dropped."""
    x = build_features(df)
    y = make_targets(df)[list(TARGET_COLUMNS)]
    y = y.dropna()
    # intersection only preserves chronological order when both inputs are monotonic;
    # both derive from the same time-sorted df, so that holds (asserted in tests).
    valid = x.index.intersection(y.index)
    return x.loc[valid], y.loc[valid]
