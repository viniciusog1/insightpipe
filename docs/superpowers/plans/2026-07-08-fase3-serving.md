# Fase 3: Serviço de Predição — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `POST /predict` responde a curva horária das próximas 24h por subsistema, carregando o modelo ativo do registry, com cache Redis e contrato Pydantic estável.

**Architecture:** `Predictor` (cache in-process de pipelines, reload por versão, verificação SHA-256) + `build_features` reusado do treino (zero skew) + `PredictionCache` (Redis, key determinística `pred:{sub}:v{ver}:{latest_measured_at}`, degrade gracioso) + rota fina que orquestra registry → cache → predição.

**Tech Stack:** FastAPI, redis.asyncio, joblib, pandas, SQLAlchemy 2 async, pytest (Postgres + Redis reais).

**Spec:** `docs/superpowers/specs/2026-07-08-insightpipe-fase3-serving-design.md`

**Duas correções à spec descobertas no planejamento** (amendar spec na Task 6):
1. `build_matrix` dropa as últimas 24 linhas (targets NaN) — serving usaria base_time 24h atrasado. Correção: extrair `build_features(df) -> X` (dropna só em X); `build_matrix` passa a reusá-lo. Comportamento do treino inalterado (testes existentes provam).
2. Key do cache usa `max(measured_at)` do subsistema (consulta leve, via `latest_measured_at()` já existente) em vez do base_time derivado das features — permite lookup ANTES de carregar série/montar features, então o hit economiza o trabalho todo. Determinismo preservado (mesmo estado de dados → mesma key).

**Convenções:** TDD estrito; gates por task: `set -o pipefail; uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q` (Postgres+Redis: `docker compose up -d postgres redis`); commits pequenos sem trailer de co-autoria (identidade git já configurada no repo).

---

### Task 0: Branch + dependência redis + infra de teste

**Files:**
- Modify: `pyproject.toml`, `.github/workflows/ci.yml`, `tests/conftest.py`

- [ ] **Step 0.1:** `git checkout -b feat/fase3-serving`
- [ ] **Step 0.2:** `uv add redis` (cliente direto; hoje só vem transitivo via arq)
- [ ] **Step 0.3:** CI — adicionar service redis e env var em `.github/workflows/ci.yml` (dentro de `jobs.quality`):

```yaml
      redis:
        image: redis:7-alpine
        ports:
          - 6379:6379
        options: >-
          --health-cmd "redis-cli ping"
          --health-interval 5s
          --health-timeout 3s
          --health-retries 10
```

e em `env:` do job: `INSIGHTPIPE_TEST_REDIS_URL: redis://localhost:6379/15`

- [ ] **Step 0.4:** `tests/conftest.py` — fixture Redis (db 15, flush por teste):

```python
# adições em tests/conftest.py
from collections.abc import AsyncIterator  # já importado

from redis.asyncio import Redis

# Dedicated test database (15) so tests never touch the ARQ broker db.
TEST_REDIS_URL = os.environ.get("INSIGHTPIPE_TEST_REDIS_URL", "redis://localhost:6380/15")


@pytest.fixture
async def redis_client() -> AsyncIterator[Redis]:
    client = Redis.from_url(TEST_REDIS_URL)
    await client.flushdb()
    yield client
    await client.aclose()
```

- [ ] **Step 0.5:** Criar `__init__.py` VAZIOS em: `tests/`, `tests/api/`, `tests/core/`, `tests/ingestion/`, `tests/ml/`, `tests/repositories/`, `tests/worker/` — torna `tests` um pacote e permite que Tasks 4–5 importem helpers (`_register_artifact`, `_seed_recent`, `TEST_REDIS_URL`) entre módulos de teste em vez de duplicá-los. Rodar `uv run pytest -q` — os 47 testes existentes devem continuar passando (pytest resolve `tests.xxx` normalmente com rootdir no repo).
- [ ] **Step 0.6:** Gates verdes. Commit `chore: add redis client dep and test infra`.

---

### Task 1: `build_features` (refactor de features.py, TDD)

**Files:**
- Modify: `src/insightpipe/ml/features.py`
- Modify: `tests/ml/test_features.py`

- [ ] **Step 1.1 (RED):** adicionar teste em `tests/ml/test_features.py`:

```python
def test_build_features_keeps_rows_without_future_targets() -> None:
    df = _series()  # 400h
    x = build_features(df)

    # build_matrix loses the last 24 rows (NaN targets); build_features must not.
    assert x.index[-1] == df.index[-1]
    assert list(x.columns) == list(FEATURE_COLUMNS)
    assert not x.isna().any().any()

    x_m, y_m = build_matrix(df)
    assert x_m.index[-1] == df.index[-1 - 24]  # unchanged training behavior
```

Import `build_features` no topo do teste (vai falhar na coleta — RED). Rodar: `uv run pytest tests/ml/test_features.py -q` → FAIL (ImportError).

- [ ] **Step 1.2 (GREEN):** refatorar `src/insightpipe/ml/features.py` — substituir `build_matrix` por:

```python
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
    valid = x.index.intersection(y.index)
    return x.loc[valid], y.loc[valid]
```

- [ ] **Step 1.3:** todos os testes de `tests/ml/` verdes (comportamento do treino inalterado). Gates completos. Commit `refactor: extract build_features for serving (no target requirement)`.

---

### Task 2: `PredictionCache` (Redis, TDD)

**Files:**
- Create: `src/insightpipe/core/cache.py`
- Test: `tests/core/test_cache.py`

- [ ] **Step 2.1 (RED):**

```python
# tests/core/test_cache.py
"""PredictionCache: JSON roundtrip, TTL, graceful degradation when Redis is down."""

from redis.asyncio import Redis

from insightpipe.core.cache import PredictionCache


async def test_get_returns_none_on_miss(redis_client: Redis) -> None:
    cache = PredictionCache(redis_client)

    assert await cache.get("pred:SE:v1:2026-01-01T00:00:00+00:00") is None


async def test_set_then_get_roundtrip_with_ttl(redis_client: Redis) -> None:
    cache = PredictionCache(redis_client)
    value = {"subsystem": "SE", "predictions": [1.0, 2.0]}

    await cache.set("pred:SE:v1:x", value, ttl=3600)

    assert await cache.get("pred:SE:v1:x") == value
    assert 0 < await redis_client.ttl("pred:SE:v1:x") <= 3600


async def test_degrades_gracefully_when_redis_unavailable() -> None:
    dead = Redis.from_url("redis://localhost:6399/0", socket_connect_timeout=0.2)
    cache = PredictionCache(dead)

    assert await cache.get("k") is None  # no exception
    await cache.set("k", {"a": 1})  # no exception
    await dead.aclose()
```

Rodar `uv run pytest tests/core/test_cache.py -q` → FAIL (módulo não existe).

- [ ] **Step 2.2 (GREEN):**

```python
# src/insightpipe/core/cache.py
"""Redis-backed prediction cache. Cache failures must never break predictions."""

import json
import logging
from typing import Any

from redis.asyncio import Redis

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 3600


class PredictionCache:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await self._redis.get(key)
        except Exception:
            logger.warning("prediction cache unavailable on get(%s)", key, exc_info=True)
            return None
        if raw is None:
            return None
        return json.loads(raw)  # type: ignore[no-any-return]

    async def set(self, key: str, value: dict[str, Any], ttl: int = DEFAULT_TTL_SECONDS) -> None:
        try:
            await self._redis.set(key, json.dumps(value), ex=ttl)
        except Exception:
            logger.warning("prediction cache unavailable on set(%s)", key, exc_info=True)
```

- [ ] **Step 2.3:** GREEN + gates. Commit `feat: add Redis prediction cache with graceful degradation`.

---

### Task 3: `Predictor` — carregamento de modelo com reload por versão + SHA-256 (TDD)

**Files:**
- Create: `src/insightpipe/ml/predictor.py`
- Test: `tests/ml/test_predictor_loading.py`

- [ ] **Step 3.1 (RED):**

```python
# tests/ml/test_predictor_loading.py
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
            test_mae=Decimal("1"), test_rmse=Decimal("1"),
            test_mape=Decimal("0.01"), baseline_mae=Decimal("2"),
            metrics={}, artifact_path=str(artifact), artifact_sha256=sha,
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
```

Rodar → FAIL (módulo não existe).

- [ ] **Step 3.2 (GREEN):**

```python
# src/insightpipe/ml/predictor.py
"""Serve predictions from the active registered model per subsystem."""

import hashlib
import io
import logging
from typing import Any

import joblib
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.repositories.model_versions import ModelVersionRepository

logger = logging.getLogger(__name__)


class ModelNotAvailableError(Exception):
    pass


class ArtifactIntegrityError(Exception):
    pass


class NoDataError(Exception):
    pass


class Predictor:
    """Loads active pipelines lazily and reloads when a new version is promoted."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._pipelines: dict[str, tuple[int, Any]] = {}

    async def get_active_pipeline(self, subsystem: str) -> tuple[int, Any]:
        async with self._session_factory() as session:
            model = await ModelVersionRepository(session).latest_active(subsystem)
        if model is None:
            raise ModelNotAvailableError(f"no active model for subsystem {subsystem}")

        cached = self._pipelines.get(subsystem)
        if cached is not None and cached[0] == model.version:
            return cached

        from pathlib import Path

        data = Path(model.artifact_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != model.artifact_sha256:
            raise ArtifactIntegrityError(
                f"artifact SHA-256 mismatch for {subsystem} v{model.version}"
            )
        pipeline = joblib.load(io.BytesIO(data))
        self._pipelines[subsystem] = (model.version, pipeline)
        logger.info("loaded model %s v%d", subsystem, model.version)
        return self._pipelines[subsystem]
```

(Mover o `from pathlib import Path` para o topo do arquivo — mostrado inline só por clareza do diff.)

- [ ] **Step 3.3:** GREEN + gates. Commit `feat: add Predictor model loading with version reload and SHA check`.

---

### Task 4: `Predictor.predict` — curva 24h a partir do último dado (TDD)

**Files:**
- Modify: `src/insightpipe/ml/predictor.py`
- Test: `tests/ml/test_predictor_predict.py`

- [ ] **Step 4.1 (RED):**

```python
# tests/ml/test_predictor_predict.py
"""Predictor.predict: 24h curve anchored at the latest complete-feature hour."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ingestion.parser import LoadRecord
from insightpipe.ml.predictor import NoDataError, Predictor
from insightpipe.repositories.load_measurements import LoadMeasurementRepository

from tests.ml.test_predictor_loading import _register_artifact  # reuse helper


def _now_hour() -> datetime:
    return datetime.now(UTC).replace(minute=0, second=0, microsecond=0)


async def _seed_recent(
    session_factory: async_sessionmaker[AsyncSession], *, hours: int = 24 * 14
) -> datetime:
    """Synthetic sinusoid ending at the current hour; returns the last timestamp."""
    end = _now_hour()
    start = end - timedelta(hours=hours - 1)
    records = [
        LoadRecord(
            "SE",
            start + timedelta(hours=i),
            Decimal(f"{100.0 + 10.0 * np.sin(2 * np.pi * i / 24):.3f}"),
        )
        for i in range(hours)
    ]
    async with session_factory() as session:
        await LoadMeasurementRepository(session).upsert_many(records)
        await session.commit()
    return end


async def test_predicts_24_values_anchored_at_latest_data(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    last = await _seed_recent(session_factory)
    await _register_artifact(session_factory, tmp_path)
    predictor = Predictor(session_factory)

    result = await predictor.predict("SE")

    assert result.subsystem == "SE"
    assert result.model_version == 1
    assert result.base_time == last
    assert len(result.values) == 24
    assert all(isinstance(v, float) for v in result.values)
    # sane range for the synthetic series (sinusoid around 100 ± 10)
    assert all(50.0 < v < 150.0 for v in result.values)


async def test_raises_no_data_when_series_empty(
    session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
) -> None:
    await _register_artifact(session_factory, tmp_path)
    predictor = Predictor(session_factory)

    with pytest.raises(NoDataError, match="SE"):
        await predictor.predict("SE")
```

Rodar → FAIL (`predict` não existe).

- [ ] **Step 4.2 (GREEN):** adicionar a `src/insightpipe/ml/predictor.py`:

```python
# adições em predictor.py (imports no topo: dataclass, datetime/timedelta/UTC,
# pandas cast se necessário, load_series, build_features)

LOOKBACK_DAYS = 15  # 168h lag + rolling(168).shift(1) need 169h; 15d covers gaps


@dataclass(frozen=True)
class PredictionResult:
    subsystem: str
    model_version: int
    base_time: datetime
    values: list[float]  # 24 hourly values for base_time+1h .. base_time+24h


class Predictor:
    # ... métodos existentes ...

    async def predict(self, subsystem: str) -> PredictionResult:
        version, pipeline = await self.get_active_pipeline(subsystem)

        start = datetime.now(UTC) - timedelta(days=LOOKBACK_DAYS)
        df = await load_series(self._session_factory, subsystem, start=start)
        x = build_features(df) if not df.empty else df
        if x.empty:
            raise NoDataError(f"no usable data for subsystem {subsystem}")

        latest = x.tail(1)
        values = pipeline.predict(latest)[0]
        base_time = latest.index[-1].to_pydatetime()
        return PredictionResult(
            subsystem=subsystem,
            model_version=version,
            base_time=base_time,
            values=[float(v) for v in values],
        )
```

Atenção mypy: `latest.index[-1]` é `Timestamp` — `cast` se necessário (padrão do repo).

- [ ] **Step 4.3:** GREEN + gates. Commit `feat: add Predictor.predict returning 24h curve from latest data`.

---

### Task 5: Rota `POST /predict` + schemas + wiring (TDD contrato)

**Files:**
- Modify: `src/insightpipe/api/schemas.py`, `src/insightpipe/api/routes.py`, `src/insightpipe/api/app.py`
- Test: `tests/api/test_predict.py`

- [ ] **Step 5.1 (RED):**

```python
# tests/api/test_predict.py
"""Contract tests for POST /predict against real Postgres + Redis."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from asgi_lifespan import LifespanManager
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from insightpipe.api.app import create_app
from tests.conftest import TEST_REDIS_URL  # noqa: TID251  (fixture module constant)
from tests.ml.test_predictor_loading import _register_artifact
from tests.ml.test_predictor_predict import _seed_recent


@pytest.fixture
async def api_client(
    engine: AsyncEngine, test_database_url: str, redis_client: object
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(database_url=test_database_url, redis_url=TEST_REDIS_URL)
    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://test"
        ) as client,
    ):
        yield client


async def test_predict_returns_24_points_with_metadata(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    last = await _seed_recent(session_factory)
    await _register_artifact(session_factory, tmp_path)

    response = await api_client.post("/predict", json={"subsystem": "SE"})

    assert response.status_code == 200
    body = response.json()
    assert body["subsystem"] == "SE"
    assert body["model_version"] == 1
    assert body["cached"] is False
    assert body["data_lag_hours"] >= 0
    assert len(body["predictions"]) == 24
    first = datetime.fromisoformat(body["predictions"][0]["timestamp"])
    assert first == last + timedelta(hours=1)
    assert datetime.fromisoformat(body["base_time"]) == last


async def test_second_call_hits_cache(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _seed_recent(session_factory)
    await _register_artifact(session_factory, tmp_path)

    first = await api_client.post("/predict", json={"subsystem": "SE"})
    second = await api_client.post("/predict", json={"subsystem": "SE"})

    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert second.json()["predictions"] == first.json()["predictions"]


async def test_new_model_version_busts_cache(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _seed_recent(session_factory)
    await _register_artifact(session_factory, tmp_path)
    await api_client.post("/predict", json={"subsystem": "SE"})

    await _register_artifact(session_factory, tmp_path)  # v2 promoted
    response = await api_client.post("/predict", json={"subsystem": "SE"})

    assert response.json()["model_version"] == 2
    assert response.json()["cached"] is False


async def test_invalid_subsystem_is_422(api_client: httpx.AsyncClient) -> None:
    response = await api_client.post("/predict", json={"subsystem": "XX"})

    assert response.status_code == 422


async def test_no_active_model_is_404(
    api_client: httpx.AsyncClient, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    await _seed_recent(session_factory)

    response = await api_client.post("/predict", json={"subsystem": "SE"})

    assert response.status_code == 404
    assert "no active model" in response.json()["detail"]


async def test_no_data_is_404(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _register_artifact(session_factory, tmp_path)

    response = await api_client.post("/predict", json={"subsystem": "SE"})

    assert response.status_code == 404
    assert "no data" in response.json()["detail"]
```

Rodar → FAIL (schemas/rota não existem; `create_app` não aceita `redis_url`).

- [ ] **Step 5.2 (GREEN) — schemas** (`src/insightpipe/api/schemas.py`, adições):

```python
from typing import Literal  # topo

Subsystem = Literal["N", "NE", "S", "SE"]


class PredictRequest(BaseModel):
    subsystem: Subsystem


class PredictionPoint(BaseModel):
    timestamp: datetime
    load_mwmed: float


class PredictResponse(BaseModel):
    subsystem: str
    model_version: int
    base_time: datetime
    data_lag_hours: int
    generated_at: datetime
    cached: bool
    predictions: list[PredictionPoint]
```

- [ ] **Step 5.3 (GREEN) — app wiring** (`src/insightpipe/api/app.py`):

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from insightpipe.api.routes import router
from insightpipe.core.cache import PredictionCache
from insightpipe.core.config import get_settings
from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.ml.predictor import Predictor


def create_app(database_url: str | None = None, redis_url: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(database_url)
        session_factory = create_session_factory(engine)
        redis = Redis.from_url(redis_url or get_settings().redis_url)
        app.state.session_factory = session_factory
        app.state.predictor = Predictor(session_factory)
        app.state.prediction_cache = PredictionCache(redis)
        try:
            yield
        finally:
            await redis.aclose()
            await engine.dispose()

    app = FastAPI(title="InsightPipe", version="0.1.0", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
```

- [ ] **Step 5.4 (GREEN) — rota** (`src/insightpipe/api/routes.py`, adições):

```python
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Query, Request

from insightpipe.api.schemas import (
    PredictionPoint,
    PredictRequest,
    PredictResponse,
    # ... existentes
)
from insightpipe.core.cache import PredictionCache
from insightpipe.ml.predictor import ModelNotAvailableError, NoDataError, Predictor


@router.post("/predict")
async def predict(body: PredictRequest, request: Request) -> PredictResponse:
    predictor: Predictor = request.app.state.predictor
    cache: PredictionCache = request.app.state.prediction_cache

    # 1. resolve active version (raises 404 if none) — needed for the cache key
    try:
        version, _ = await predictor.get_active_pipeline(body.subsystem)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # 2. latest data timestamp (cheap query) — completes the deterministic cache key
    freshness = await LoadMeasurementRepository(
        # reuse the request-scoped session dependency style used elsewhere:
        # simplest here is a short-lived session from the factory
    )
    # (ver nota abaixo — implementação real usa session_factory do app.state)

    ...
```

**Implementação completa da rota** (a de verdade, sem reticências):

```python
@router.post("/predict")
async def predict(body: PredictRequest, request: Request) -> PredictResponse:
    predictor: Predictor = request.app.state.predictor
    cache: PredictionCache = request.app.state.prediction_cache
    session_factory = request.app.state.session_factory

    try:
        version, _ = await predictor.get_active_pipeline(body.subsystem)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    async with session_factory() as session:
        freshness = await LoadMeasurementRepository(session).latest_measured_at()
    latest = freshness.get(body.subsystem)
    if latest is None:
        raise HTTPException(status_code=404, detail=f"no data for subsystem {body.subsystem}")

    key = f"pred:{body.subsystem}:v{version}:{latest.isoformat()}"
    if (hit := await cache.get(key)) is not None:
        return PredictResponse(**{**hit, "cached": True})

    try:
        result = await predictor.predict(body.subsystem)
    except NoDataError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    now = datetime.now(UTC)
    response = PredictResponse(
        subsystem=result.subsystem,
        model_version=result.model_version,
        base_time=result.base_time,
        data_lag_hours=int((now - result.base_time).total_seconds() // 3600),
        generated_at=now,
        cached=False,
        predictions=[
            PredictionPoint(
                timestamp=result.base_time + timedelta(hours=h + 1),
                load_mwmed=round(value, 3),
            )
            for h, value in enumerate(result.values)
        ],
    )
    await cache.set(key, response.model_dump(mode="json"))
    return response
```

(Imports: `timedelta`, `LoadMeasurementRepository`. O primeiro bloco com `...` acima é rascunho ilustrativo — implementar SOMENTE esta versão completa.)

- [ ] **Step 5.5:** testes de contrato GREEN (`uv run pytest tests/api -q`), suíte inteira verde, gates completos. Nota: teste antigo `tests/api/test_endpoints.py` usa `create_app(database_url=...)` — assinatura continua compatível (novo param tem default). Commit `feat: add POST /predict with Redis cache and model registry integration`.

---

### Task 6: E2E real + docs + PR

- [ ] **Step 6.1:** `docker compose up -d postgres redis` + smoke real:

```bash
uv run uvicorn insightpipe.api.app:app --port 8002 &   # dev DB tem dados + modelos reais
sleep 3
curl -s -X POST localhost:8002/predict -H 'content-type: application/json' -d '{"subsystem":"SE"}' | python3 -m json.tool | head -30
curl -s -X POST localhost:8002/predict -H 'content-type: application/json' -d '{"subsystem":"SE"}' | python3 -c "import json,sys; print('cached:', json.load(sys.stdin)['cached'])"
kill %1
```

Esperado: 200 com 24 pontos, base_time = última hora ONS; segunda chamada `cached: true`.

- [ ] **Step 6.2:** amendar spec (`docs/superpowers/specs/2026-07-08-insightpipe-fase3-serving-design.md`): seção de features → `build_features` (nota: build_matrix dropava últimas 24h); seção cache → key usa `max(measured_at)` com lookup antes da montagem de features. Registrar como "revisado durante implementação".
- [ ] **Step 6.3:** README: status Fase 3 ✅ (endpoint, exemplo de request/response resumido, cache), riscar F3 do roadmap, adicionar `curl` de exemplo no Running locally.
- [ ] **Step 6.4:** Gates finais + commit `docs: update spec and README with Fase 3 results`.
- [ ] **Step 6.5:** Push, `gh pr create` (título "Fase 3: prediction serving", corpo com contrato + decisões + resultados do smoke), CI verde, usuário mergeia (merge commit).

---

## Self-review (feito na escrita)
- Cobertura da spec: contrato ✓ Predictor/reload/SHA ✓ features sem skew (via build_features) ✓ cache Redis + degrade ✓ erros 422/404/500(integridade — sobe como exceção não tratada, aceitável) ✓ testes de contrato incl. cache hit e version bump ✓ infra Redis teste/CI ✓.
- Placeholders: bloco ilustrativo com `...` na Task 5 está explicitamente marcado como rascunho com a versão completa logo abaixo — nenhum outro.
- Consistência de tipos: `get_active_pipeline -> tuple[int, Any]`, `PredictionResult.values: list[float]`, `create_app(database_url, redis_url)` — batem entre Tasks 3–5. Helpers de teste reusados entre arquivos (`_register_artifact`, `_seed_recent`) via import — requer `tests/` importável… **atenção**: import `from tests.conftest import TEST_REDIS_URL` falhou na Fase 2 (tests não é pacote). Solução no plano: nos testes da Task 5, usar a fixture `redis_client` (já injeta) e ler `TEST_REDIS_URL` via `os.environ.get` duplicado localmente OU adicionar `tests/__init__.py` e `tests/ml/__init__.py` para permitir imports entre módulos de teste. **Decisão: criar `tests/__init__.py`, `tests/ml/__init__.py`, `tests/api/__init__.py`, `tests/core/__init__.py`, `tests/repositories/__init__.py`, `tests/ingestion/__init__.py`, `tests/worker/__init__.py` (vazios) na Task 0**, habilitando reuso de helpers — mais limpo que duplicar seed/registro em 3 arquivos.
