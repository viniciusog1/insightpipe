# InsightPipe

[![CI](https://github.com/viniciusog1/insightpipe/actions/workflows/ci.yml/badge.svg)](https://github.com/viniciusog1/insightpipe/actions/workflows/ci.yml)

End-to-end ML pipeline in production style: automated data collection → storage → model training → prediction serving → observability. Built on real data from the Brazilian power grid.

**Domain:** hourly electricity load of Brazil's four interconnected subsystems (N, NE, S, SE/CO), from the [ONS open data portal](https://dados.ons.org.br/dataset/curva-carga) (CC-BY). **ML goal (upcoming phases):** forecast the next 24 hours of hourly load per subsystem.

```
ONS open data (CKAN/S3) ──httpx──▶ Ingestion ──▶ Postgres ──▶ Features/Training ──▶ /predict ──▶ Monitoring
                                   (ARQ cron)                  [Fase 2]             [Fase 3]     [Fase 4]
```

## Status: Fase 4 — MLOps ✅

- **Fase 1 — ingestion + storage** ✅: scheduled ARQ cron ingestion (idempotent chunked upsert absorbing ONS revisions), historical backfill (~190k hourly measurements), run auditing in `ingestion_runs`, status API (`/health`, `/ingestion/status`, `/ingestion/runs`).
- **Fase 2 — training** ✅: leak-free feature engineering (recent + seasonal lags, past-only rolling stats, local-time calendar + BR holidays), one multi-output Ridge per subsystem predicting the full next-24h curve, temporal train/test split, versioned `.joblib` artifacts registered in `model_versions` (metrics, data window, SHA-256, active flag).
- **Model beats the seasonal-naive baseline in all four subsystems** (test = last 8 weeks of real data):

| Subsystem | MAE (MW) | Naive MAE | MAPE |
|---|---|---|---|
| N | 282 | 369 | 3.4% |
| NE | 472 | 648 | 3.8% |
| S | 919 | 1283 | 7.4% |
| SE/CO | 1783 | 2482 | 4.5% |

- **Fase 3 — prediction serving** ✅: `POST /predict` returns the next-24h hourly load curve from the active registered model. Features are built by the exact training pipeline (no training/serving skew), model artifacts are SHA-256-verified and hot-reloaded on promotion, responses are cached in Redis with a deterministic key (busted automatically by new data or a new model version), and data staleness is explicit (`base_time`, `data_lag_hours`).

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"subsystem":"SE"}'
# {"subsystem":"SE","model_version":2,"base_time":"2026-07-08T02:00:00Z","data_lag_hours":47,
#  "cached":false,"predictions":[{"timestamp":"2026-07-08T03:00:00Z","load_mwmed":36631.257}, ...]}
```

- **Fase 4 — MLOps** ✅: weekly automated retraining with a **promotion gate** (candidate must beat the naive baseline and not regress vs the active model; manual override via `POST /models/{subsystem}/promote/{version}`), daily **continuous evaluation** (backtest of the active model against realized load, persisted in `model_evaluations`) with **drift detection** (realized MAE > 1.5× test MAE — already caught a real drift event in the S subsystem), model registry API (`GET /models`), and full observability: `/metrics` (Prometheus) + provisioned Grafana dashboard (predicted vs real curve, realized MAE, drift flags, latency, cache hit rate, data freshness).
- **Quality gates**: pytest (unit + integration against real Postgres and Redis), ruff, mypy strict, GitHub Actions.

## Stack

Python 3.13 · uv · FastAPI · SQLAlchemy 2 (async) + asyncpg · Alembic · Postgres 16 · ARQ + Redis · httpx · Docker Compose · pytest / ruff / mypy

## Running locally

```bash
docker compose up -d postgres redis prometheus grafana
cp .env.example .env
uv sync
uv run alembic upgrade head
uv run python -m insightpipe.ingestion.backfill --from-year 2024   # real ONS data
uv run python -m insightpipe.ml.train_cli --subsystem all          # train + register models
uv run uvicorn insightpipe.api.app:app --reload                    # http://localhost:8000/docs
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"subsystem":"SE"}'
uv run arq insightpipe.worker.settings.WorkerSettings              # crons: ingest, retrain, evaluate
```

Observability: Grafana at http://localhost:3001 (admin/admin, dashboard "InsightPipe — ML Observability"), Prometheus at http://localhost:9091. Ports 5433/6380/9091/3001 avoid clashes with other local stacks.

Tests and gates:

```bash
uv run pytest && uv run ruff check . && uv run mypy
```

Integration tests use a dedicated database (`INSIGHTPIPE_TEST_DATABASE_URL`, default `insightpipe_test` on port 5433) so they can never touch dev data.

## Architecture

```
src/insightpipe/
├── core/          # settings (pydantic-settings), async engine/session helpers
├── models/        # LoadMeasurement (unique subsystem+measured_at), IngestionRun
├── repositories/  # chunked bulk upsert, freshness query, run lifecycle
├── ingestion/     # ONSClient (CKAN discovery + CSV download) → parser → service
├── ml/            # dataset, features, training, Predictor, retraining gate, evaluation
├── api/           # FastAPI app factory, routes, schemas, PredictionService
└── worker/        # ARQ settings + crons (ingest daily, retrain weekly, evaluate daily)
```

Observability provisioning (Prometheus config, Grafana datasources + dashboard) lives in [observability/](observability/).

Timestamps are published by ONS in naive Brasília time; the parser converts them to UTC at the boundary and everything downstream is timezone-aware.

## Roadmap

- ~~**Fase 2** — feature engineering + offline training~~ ✅
- ~~**Fase 3** — prediction serving (`POST /predict`)~~ ✅
- ~~**Fase 4** — async retraining, model registry, drift monitoring (Prometheus/Grafana)~~ ✅
- **Fase 5** — cloud deploy

Design docs live in [docs/superpowers/specs/](docs/superpowers/specs/).
