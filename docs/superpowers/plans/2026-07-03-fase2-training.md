# Fase 2: Feature Engineering + Treino Offline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Treinar, avaliar e versionar 4 modelos Ridge multi-output (24h à frente, um por subsistema) sobre os dados da Fase 1, com registro em Postgres.

**Architecture:** Pandas puro para features (funções determinísticas testáveis), sklearn Pipeline (StandardScaler+Ridge) para o modelo, artefato joblib em `models/` + linha em `model_versions`. CLI `python -m insightpipe.ml.train`. Baseline naive sazonal (carga de 24h atrás) é o critério de aceite.

**Tech Stack:** pandas, scikit-learn, joblib, holidays, SQLAlchemy 2 async, Alembic, pytest.

**Spec:** `docs/superpowers/specs/2026-07-03-insightpipe-fase2-training-design.md`

**Convenções do repo:** TDD (RED antes de GREEN), gates a cada task (`set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q`), commits pequenos. Testes de banco usam fixtures `engine`/`session_factory` de `tests/conftest.py` (Postgres real, porta 5433).

---

### Task 0: Branch + dependências

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 0.1:** `git checkout -b feat/fase2-training`
- [ ] **Step 0.2:** `uv add pandas scikit-learn joblib holidays && uv add --dev pandas-stubs`
- [ ] **Step 0.3:** mypy: sklearn/joblib/holidays não têm stubs. Adicionar ao `pyproject.toml`:

```toml
[[tool.mypy.overrides]]
module = ["sklearn.*", "joblib.*", "holidays.*"]
ignore_missing_imports = true
```

- [ ] **Step 0.4:** Gates (`uv run ruff check . && uv run mypy && uv run pytest -q`) verdes. Commit `chore: add ML dependencies (pandas, scikit-learn, joblib, holidays)`.

---

### Task 1: Modelo `ModelVersion` + migration 2

**Files:**
- Create: `src/insightpipe/models/model_version.py`
- Modify: `src/insightpipe/models/__init__.py`
- Create: `alembic/versions/*_create_model_versions.py` (autogenerate)

- [ ] **Step 1.1:** Criar o modelo:

```python
# src/insightpipe/models/model_version.py
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import Boolean, DateTime, Integer, Numeric, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from insightpipe.models.base import Base


class ModelVersion(Base):
    """One trained artifact for one subsystem, with its evaluation metrics."""

    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("subsystem", "version", name="uq_subsystem_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    subsystem: Mapped[str] = mapped_column(String(4))
    version: Mapped[int] = mapped_column(Integer)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    data_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    data_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    test_mae: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    test_rmse: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    test_mape: Mapped[Decimal] = mapped_column(Numeric(8, 5))
    baseline_mae: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB)
    artifact_path: Mapped[str] = mapped_column(String(255))
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
```

- [ ] **Step 1.2:** Exportar em `src/insightpipe/models/__init__.py` (adicionar import + `__all__`).
- [ ] **Step 1.3:** `uv run alembic revision --autogenerate -m "create model_versions"` e conferir o arquivo gerado (tabela + unique constraint + JSONB).
- [ ] **Step 1.4:** `uv run alembic upgrade head`; conferir com `docker compose exec -T postgres psql -U insightpipe -c "\d model_versions"`.
- [ ] **Step 1.5:** Gates verdes. Commit `feat: add model_versions table`.

---

### Task 2: `ModelVersionRepository`

**Files:**
- Create: `src/insightpipe/repositories/model_versions.py`
- Test: `tests/repositories/test_model_versions.py`

- [ ] **Step 2.1:** Teste RED:

```python
# tests/repositories/test_model_versions.py
"""ModelVersionRepository: versioning + registration, against real Postgres."""

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.repositories.model_versions import ModelVersionRepository


async def _register(repo: ModelVersionRepository, subsystem: str = "SE") -> None:
    await repo.register(
        subsystem=subsystem,
        data_start=datetime(2021, 1, 1, tzinfo=UTC),
        data_end=datetime(2026, 6, 30, tzinfo=UTC),
        test_mae=Decimal("500.1"),
        test_rmse=Decimal("700.2"),
        test_mape=Decimal("0.015"),
        baseline_mae=Decimal("900.9"),
        metrics={"mae_per_horizon": [500.0] * 24},
        artifact_path="models/SE/v0001.joblib",
        artifact_sha256="a" * 64,
    )


async def test_next_version_starts_at_1_and_increments(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        assert await repo.next_version("SE") == 1
        await _register(repo)
        await session.commit()

    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        assert await repo.next_version("SE") == 2
        assert await repo.next_version("N") == 1  # independent per subsystem


async def test_register_activates_new_and_deactivates_previous(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)
        await session.commit()
    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        await _register(repo)
        await session.commit()

    async with session_factory() as session:
        repo = ModelVersionRepository(session)
        active = await repo.latest_active("SE")
        assert active is not None
        assert active.version == 2
        assert active.is_active is True


async def test_latest_active_none_when_no_models(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        assert await ModelVersionRepository(session).latest_active("SE") is None
```

- [ ] **Step 2.2:** `uv run pytest tests/repositories/test_model_versions.py -q` → FAIL (módulo não existe).
- [ ] **Step 2.3:** Implementação:

```python
# src/insightpipe/repositories/model_versions.py
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from insightpipe.models import ModelVersion


class ModelVersionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def next_version(self, subsystem: str) -> int:
        stmt = select(func.max(ModelVersion.version)).where(ModelVersion.subsystem == subsystem)
        current = (await self._session.execute(stmt)).scalar_one_or_none()
        return (current or 0) + 1

    async def register(
        self,
        *,
        subsystem: str,
        data_start: datetime,
        data_end: datetime,
        test_mae: Decimal,
        test_rmse: Decimal,
        test_mape: Decimal,
        baseline_mae: Decimal,
        metrics: dict[str, Any],
        artifact_path: str,
        artifact_sha256: str,
    ) -> ModelVersion:
        """Insert a new version as active, deactivating the previous one."""
        await self._session.execute(
            update(ModelVersion)
            .where(ModelVersion.subsystem == subsystem, ModelVersion.is_active)
            .values(is_active=False)
        )
        version = ModelVersion(
            subsystem=subsystem,
            version=await self.next_version(subsystem),
            data_start=data_start,
            data_end=data_end,
            test_mae=test_mae,
            test_rmse=test_rmse,
            test_mape=test_mape,
            baseline_mae=baseline_mae,
            metrics=metrics,
            artifact_path=artifact_path,
            artifact_sha256=artifact_sha256,
            is_active=True,
        )
        self._session.add(version)
        await self._session.flush()
        return version

    async def latest_active(self, subsystem: str) -> ModelVersion | None:
        stmt = select(ModelVersion).where(
            ModelVersion.subsystem == subsystem, ModelVersion.is_active
        )
        return (await self._session.execute(stmt)).scalar_one_or_none()
```

- [ ] **Step 2.4:** Testes GREEN. Gates verdes. Commit `feat: add ModelVersionRepository`.

---

### Task 3: `dataset.load_series`

**Files:**
- Create: `src/insightpipe/ml/__init__.py` (vazio)
- Create: `src/insightpipe/ml/dataset.py`
- Test: `tests/ml/test_dataset.py`

- [ ] **Step 3.1:** Teste RED (usa Postgres seedado):

```python
# tests/ml/test_dataset.py
"""load_series: Postgres -> hourly DataFrame with gap handling."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.ml.dataset import load_series
from insightpipe.repositories.load_measurements import LoadMeasurementRepository

START = datetime(2026, 1, 1, tzinfo=UTC)


async def _seed(session_factory: async_sessionmaker[AsyncSession], hours: list[int]) -> None:
    records = [
        LoadRecord("SE", START + timedelta(hours=h), Decimal(f"{1000 + h}")) for h in hours
    ]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()


async def test_loads_hourly_series_utc_float(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0, 1, 2])

    df = await load_series(session_factory, "SE")

    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert df["load_mwmed"].dtype == "float64"
    assert list(df["load_mwmed"]) == [1000.0, 1001.0, 1002.0]


async def test_interpolates_short_gaps_up_to_3h(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0, 1, 5])  # gap of 3 missing hours (2,3,4)

    df = await load_series(session_factory, "SE")

    assert len(df) == 6  # full hourly grid
    assert df["load_mwmed"].isna().sum() == 0  # 3h gap interpolated


async def test_leaves_long_gaps_as_nan(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0, 1, 6])  # gap of 4 missing hours (2..5)

    df = await load_series(session_factory, "SE")

    assert len(df) == 7
    assert df["load_mwmed"].isna().sum() == 4


async def test_filters_by_subsystem(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await _seed(session_factory, [0])
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(
            [LoadRecord("N", START, Decimal("500"))]
        )
        await session.commit()

    df = await load_series(session_factory, "N")

    assert list(df["load_mwmed"]) == [500.0]
```

- [ ] **Step 3.2:** RED confirmado (`uv run pytest tests/ml -q`).
- [ ] **Step 3.3:** Implementação:

```python
# src/insightpipe/ml/dataset.py
"""Load one subsystem's hourly series from Postgres into a pandas DataFrame."""

from datetime import datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.models import LoadMeasurement

MAX_INTERPOLATED_GAP_HOURS = 3


async def load_series(
    session_factory: async_sessionmaker[AsyncSession],
    subsystem: str,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Hourly UTC-indexed frame with one float column `load_mwmed`.

    Full hourly grid; gaps of up to 3h linearly interpolated, longer gaps kept NaN.
    """
    stmt = (
        select(LoadMeasurement.measured_at, LoadMeasurement.load_mwmed)
        .where(LoadMeasurement.subsystem == subsystem)
        .order_by(LoadMeasurement.measured_at)
    )
    if start is not None:
        stmt = stmt.where(LoadMeasurement.measured_at >= start)
    if end is not None:
        stmt = stmt.where(LoadMeasurement.measured_at <= end)

    async with session_factory() as session:
        rows = (await session.execute(stmt)).all()

    df = pd.DataFrame(rows, columns=["measured_at", "load_mwmed"])
    df["load_mwmed"] = df["load_mwmed"].astype("float64")
    df = df.set_index(pd.DatetimeIndex(df["measured_at"], tz="UTC")).drop(columns=["measured_at"])
    if df.empty:
        return df

    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    df = df.reindex(full_index)
    return df.interpolate(method="linear", limit=MAX_INTERPOLATED_GAP_HOURS, limit_area="inside")
```

Nota: `limit=3` com `limit_area="inside"` interpola até 3 NaN consecutivos; um gap de 4+ horas fica parcialmente NaN (as 3 primeiras interpoladas, resto NaN) — comportamento do pandas. Se o teste `test_leaves_long_gaps_as_nan` falhar por isso, trocar para máscara explícita: identificar runs de NaN com tamanho >3 e restaurar NaN após interpolar:

```python
    na_run = df["load_mwmed"].isna()
    run_id = (na_run != na_run.shift()).cumsum()
    run_len = na_run.groupby(run_id).transform("sum")
    interpolated = df.interpolate(method="linear", limit_area="inside")
    interpolated.loc[na_run & (run_len > MAX_INTERPOLATED_GAP_HOURS), "load_mwmed"] = float("nan")
    return interpolated
```

- [ ] **Step 3.4:** GREEN. Gates verdes. Commit `feat: add ml.dataset.load_series with gap handling`.

---

### Task 4: `features.py`

**Files:**
- Create: `src/insightpipe/ml/features.py`
- Test: `tests/ml/test_features.py`

- [ ] **Step 4.1:** Teste RED:

```python
# tests/ml/test_features.py
"""Feature engineering: pure, deterministic, leak-free."""

import numpy as np
import pandas as pd

from insightpipe.ml.features import (
    FEATURE_COLUMNS,
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_matrix,
    make_targets,
)


def _series(hours: int = 400, start: str = "2026-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({"load_mwmed": np.arange(hours, dtype="float64")}, index=idx)


def test_lag_features_shift_backwards() -> None:
    df = add_lag_features(_series())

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
```

- [ ] **Step 4.2:** RED confirmado.
- [ ] **Step 4.3:** Implementação:

```python
# src/insightpipe/ml/features.py
"""Pure feature engineering: DataFrame in -> DataFrame out, no leakage."""

import numpy as np
import pandas as pd
from holidays import Brazil

LAGS = (24, 48, 168)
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

_BR_HOLIDAYS = Brazil()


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
    local = out.index.tz_convert("America/Sao_Paulo")
    hour = local.hour.to_numpy(dtype="float64")
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dayofweek"] = local.dayofweek.to_numpy(dtype="float64")
    out["month"] = local.month.to_numpy(dtype="float64")
    out["is_holiday"] = np.array(
        [1.0 if d in _BR_HOLIDAYS else 0.0 for d in local.date]
    )
    return out


def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {f"t_plus_{h}": df["load_mwmed"].shift(-h) for h in HORIZONS}, index=df.index
    )


def build_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligned (X, Y) with all NaN rows dropped."""
    features = add_calendar_features(add_rolling_features(add_lag_features(df)))
    x = features[list(FEATURE_COLUMNS)]
    y = make_targets(df)[list(TARGET_COLUMNS)]
    valid = ~(x.isna().any(axis=1) | y.isna().any(axis=1))
    return x.loc[valid], y.loc[valid]
```

- [ ] **Step 4.4:** GREEN. Gates verdes. Commit `feat: add leak-free feature engineering`.

---

### Task 5: `train.py` — split, métricas, baseline, treino

**Files:**
- Create: `src/insightpipe/ml/train.py`
- Test: `tests/ml/test_train.py`

- [ ] **Step 5.1:** Teste RED (série sintética com padrão diário forte — Ridge tem que bater o naive):

```python
# tests/ml/test_train.py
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

    x_train, x_test, y_train, y_test = temporal_split(x, y, test_weeks=8)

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
```

- [ ] **Step 5.2:** RED confirmado.
- [ ] **Step 5.3:** Implementação (só o core; orquestração com banco é Task 6):

```python
# src/insightpipe/ml/train.py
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
```

- [ ] **Step 5.4:** GREEN. Gates verdes. Commit `feat: add training core (split, Ridge pipeline, metrics, naive baseline)`.

---

### Task 6: `train_subsystem` — orquestração com artefato + registro

**Files:**
- Modify: `src/insightpipe/ml/train.py` (adicionar `TrainOutcome`, `train_subsystem`)
- Test: `tests/ml/test_train_subsystem.py`

- [ ] **Step 6.1:** Teste RED (Postgres seedado com série sintética):

```python
# tests/ml/test_train_subsystem.py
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

    outcome = await train_subsystem(
        session_factory, "SE", models_dir=tmp_path, test_weeks=8
    )

    assert outcome.beats_baseline
    artifact = Path(outcome.artifact_path)
    assert artifact.exists()
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()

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
```

- [ ] **Step 6.2:** RED confirmado.
- [ ] **Step 6.3:** Adicionar a `src/insightpipe/ml/train.py`:

```python
# adições em src/insightpipe/ml/train.py
import hashlib
import logging
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import joblib
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.core.db import session_scope
from insightpipe.ml.dataset import load_series
from insightpipe.ml.features import build_matrix
from insightpipe.repositories.model_versions import ModelVersionRepository

logger = logging.getLogger(__name__)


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
) -> TrainOutcome:
    df = await load_series(session_factory, subsystem)
    if len(df) < MIN_WEEKS_OF_DATA * 7 * 24:
        raise NotEnoughDataError(
            f"{subsystem}: {len(df)}h of data, need {MIN_WEEKS_OF_DATA} weeks"
        )

    x, y = build_matrix(df)
    x_train, x_test, y_train, y_test = temporal_split(x, y, test_weeks=test_weeks)
    pipeline = fit_pipeline(x_train, y_train)
    metrics = evaluate(pipeline, x_test, y_test)
    baseline = naive_baseline_mae(df, y_test.index)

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
        subsystem, version, outcome.mae, baseline, outcome.mape * 100,
    )
    return outcome
```

- [ ] **Step 6.4:** GREEN. Gates verdes. Commit `feat: add train_subsystem with artifact + registry`.

---

### Task 7: CLI `python -m insightpipe.ml.train`

**Files:**
- Create: `src/insightpipe/ml/__main__.py` — NÃO usar; CLI vive em bloco `if __name__` de um módulo dedicado, padrão do backfill. Create: `src/insightpipe/ml/train_cli.py`
- Test: `tests/ml/test_train_cli.py`

- [ ] **Step 7.1:** Teste RED:

```python
# tests/ml/test_train_cli.py
"""CLI orchestration: trains requested subsystems, continues on failure."""

from unittest.mock import AsyncMock, patch

from insightpipe.ml.train import NotEnoughDataError, TrainOutcome
from insightpipe.ml.train_cli import run_training


def _outcome(subsystem: str, mae: float = 100.0, baseline: float = 200.0) -> TrainOutcome:
    return TrainOutcome(
        subsystem=subsystem, version=1, mae=mae, baseline_mae=baseline,
        mape=0.01, artifact_path=f"models/{subsystem}/v0001.joblib",
    )


async def test_trains_all_subsystems_and_reports_success() -> None:
    with patch("insightpipe.ml.train_cli.train_subsystem", new=AsyncMock(
        side_effect=[_outcome(s) for s in ("N", "NE", "S", "SE")]
    )) as mock:
        exit_code = await run_training(AsyncMock(), ["N", "NE", "S", "SE"])

    assert exit_code == 0
    assert mock.await_count == 4


async def test_nonzero_exit_when_one_fails_but_others_continue() -> None:
    with patch("insightpipe.ml.train_cli.train_subsystem", new=AsyncMock(
        side_effect=[_outcome("N"), NotEnoughDataError("NE"), _outcome("S"), _outcome("SE")]
    )) as mock:
        exit_code = await run_training(AsyncMock(), ["N", "NE", "S", "SE"])

    assert exit_code == 1
    assert mock.await_count == 4


async def test_nonzero_exit_when_model_loses_to_baseline() -> None:
    with patch("insightpipe.ml.train_cli.train_subsystem", new=AsyncMock(
        return_value=_outcome("SE", mae=300.0, baseline=200.0)
    )):
        exit_code = await run_training(AsyncMock(), ["SE"])

    assert exit_code == 1
```

- [ ] **Step 7.2:** RED confirmado.
- [ ] **Step 7.3:** Implementação:

```python
# src/insightpipe/ml/train_cli.py
"""Train models: `python -m insightpipe.ml.train_cli --subsystem all`."""

import argparse
import asyncio
import logging
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.ml.train import TEST_WEEKS_DEFAULT, train_subsystem

logger = logging.getLogger(__name__)

SUBSYSTEMS = ("N", "NE", "S", "SE")


async def run_training(
    session_factory: async_sessionmaker[AsyncSession],
    subsystems: list[str],
    *,
    models_dir: Path = Path("models"),
    test_weeks: int = TEST_WEEKS_DEFAULT,
) -> int:
    failed = False
    for subsystem in subsystems:
        try:
            outcome = await train_subsystem(
                session_factory, subsystem, models_dir=models_dir, test_weeks=test_weeks
            )
        except Exception:
            logger.exception("training failed for %s, continuing", subsystem)
            failed = True
            continue
        beats = "beats baseline" if outcome.beats_baseline else "LOSES TO BASELINE"
        print(
            f"{outcome.subsystem:>3} v{outcome.version}: "
            f"MAE={outcome.mae:.1f} vs naive={outcome.baseline_mae:.1f} "
            f"MAPE={outcome.mape * 100:.2f}% -> {beats}"
        )
        if not outcome.beats_baseline:
            failed = True
    return 1 if failed else 0


async def _main(subsystems: list[str], test_weeks: int) -> int:
    engine = create_engine()
    try:
        return await run_training(
            create_session_factory(engine), subsystems, test_weeks=test_weeks
        )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train 24h-ahead load forecasting models")
    parser.add_argument("--subsystem", default="all", choices=[*SUBSYSTEMS, "all"])
    parser.add_argument("--test-weeks", type=int, default=TEST_WEEKS_DEFAULT)
    args = parser.parse_args()

    chosen = list(SUBSYSTEMS) if args.subsystem == "all" else [args.subsystem]
    raise SystemExit(asyncio.run(_main(chosen, args.test_weeks)))
```

- [ ] **Step 7.4:** GREEN. Gates verdes. Commit `feat: add training CLI`.

---

### Task 8: Treino real + README + PR

- [ ] **Step 8.1:** Treino com dados reais: `uv run python -m insightpipe.ml.train_cli --subsystem all`. Esperado: 4 linhas, todas "beats baseline", exit 0. Conferir `models/` e `SELECT subsystem, version, test_mae, baseline_mae, is_active FROM model_versions` via psql.
- [ ] **Step 8.2:** README: atualizar seção Status (Fase 2 ✅ com métricas reais MAE/MAPE por subsistema vs baseline) e Roadmap (riscar F2).
- [ ] **Step 8.3:** Gates completos verdes. Commit `docs: update README with Fase 2 results`.
- [ ] **Step 8.4:** Push branch, `gh pr create --title "Fase 2: feature engineering + offline training" --body` com resumo (componentes, métricas reais, critério de aceite atingido). CI verde. Merge (squash? não — merge commit preserva história TDD; usar merge padrão).

---

## Self-review (feito na escrita)
- Cobertura da spec: dataset ✓ features ✓ train/split/métricas/baseline ✓ registry+migration ✓ CLI ✓ critério de aceite (Task 8.1 + exit code) ✓ tratamento de erros (NotEnoughDataError, continua-e-falha no CLI) ✓ ordem dump→hash→insert ✓.
- Sem placeholders; código completo em todos os steps.
- Consistência de tipos: `TrainOutcome`, `train_subsystem(session_factory, subsystem, *, models_dir, test_weeks)`, `run_training(session_factory, subsystems, *, models_dir, test_weeks)` — assinaturas batem entre Tasks 5–7.
