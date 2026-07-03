# InsightPipe

[![CI](https://github.com/viniciusog1/insightpipe/actions/workflows/ci.yml/badge.svg)](https://github.com/viniciusog1/insightpipe/actions/workflows/ci.yml)

End-to-end ML pipeline in production style: automated data collection → storage → model training → prediction serving → observability. Built on real data from the Brazilian power grid.

**Domain:** hourly electricity load of Brazil's four interconnected subsystems (N, NE, S, SE/CO), from the [ONS open data portal](https://dados.ons.org.br/dataset/curva-carga) (CC-BY). **ML goal (upcoming phases):** forecast the next 24 hours of hourly load per subsystem.

```
ONS open data (CKAN/S3) ──httpx──▶ Ingestion ──▶ Postgres ──▶ Features/Training ──▶ /predict ──▶ Monitoring
                                   (ARQ cron)                  [Fase 2]             [Fase 3]     [Fase 4]
```

## Status: Fase 1 — ingestion + storage ✅

- **Scheduled ingestion**: ARQ cron re-ingests the current year after both daily ONS publication windows; revisions are absorbed by idempotent bulk upsert (`ON CONFLICT`, chunked for asyncpg's parameter limit).
- **Historical backfill**: `python -m insightpipe.ingestion.backfill --from-year 2021` — ~190k hourly measurements ingested for training.
- **Auditability**: every run recorded in `ingestion_runs` (trigger, period, row count, error).
- **API**: `GET /health`, `GET /ingestion/status` (last run + per-subsystem data freshness), `GET /ingestion/runs`.
- **Quality gates**: pytest (unit + integration against real Postgres), ruff, mypy strict, GitHub Actions.

## Stack

Python 3.13 · uv · FastAPI · SQLAlchemy 2 (async) + asyncpg · Alembic · Postgres 16 · ARQ + Redis · httpx · Docker Compose · pytest / ruff / mypy

## Running locally

```bash
docker compose up -d postgres redis
cp .env.example .env
uv sync
uv run alembic upgrade head
uv run python -m insightpipe.ingestion.backfill --from-year 2024   # real ONS data
uv run uvicorn insightpipe.api.app:app --reload                    # http://localhost:8000/docs
uv run arq insightpipe.worker.settings.WorkerSettings              # scheduled ingestion
```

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
├── api/           # FastAPI app factory, routes, schemas
└── worker/        # ARQ settings + daily cron task
```

Timestamps are published by ONS in naive Brasília time; the parser converts them to UTC at the boundary and everything downstream is timezone-aware.

## Roadmap

- **Fase 2** — feature engineering + offline training (scikit-learn, versioned artifacts)
- **Fase 3** — prediction serving (`POST /predict`)
- **Fase 4** — async retraining, model registry, drift monitoring (Prometheus/Grafana)
- **Fase 5** — cloud deploy

Design docs live in [docs/superpowers/specs/](docs/superpowers/specs/).
