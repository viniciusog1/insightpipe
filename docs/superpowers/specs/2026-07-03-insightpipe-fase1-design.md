# InsightPipe — Fase 1: Ingestão + Armazenamento

## Contexto

Novo projeto de portfólio (pasta `/Users/viniciusoliveira/Documents/insightpipe`, vazia). Objetivo: pipeline completo de ML em produção — coleta → armazena → treina → serve → observa — unindo RPA/automação, back-end Python e a meta de ML Engineer. Reusa padrões do StockGuardian (camadas Repository + Service, FastAPI, SQLAlchemy 2 async, ARQ, Docker, gates).

**Decisões tomadas no brainstorm (com o usuário):**
1. **Domínio:** carga de energia elétrica do Brasil — dados abertos ONS.
2. **Problema de ML (Fase 2+):** prever a curva horária de carga das próximas 24h.
3. **Pilar RPA:** ingestão agendada via `httpx` + ARQ cron (sem Playwright na Fase 1).
4. **Esqueleto:** greenfield enxuto — sem JWT/RBAC/Redis até precisar; copiar padrões, não código.

**Fonte de dados (verificada em 2026-07-03):**
- Dataset [Curva de Carga Horária](https://dados.ons.org.br/dataset/curva-carga) no portal CKAN da ONS (`dados.ons.org.br`), licença CC-BY.
- Dado horário por subsistema (N, NE, S, SE/CO), CSVs anuais hospedados em S3 público (`https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/...`), histórico desde ~2000, atualização diária (12h e 19h).
- Descoberta de resources via CKAN API: `GET https://dados.ons.org.br/api/3/action/package_show?id=curva-carga`.
- **Colunas confirmadas (amostra 2026-07-03):** `id_subsistema;nom_subsistema;din_instante;val_cargaenergiahomwmed` — separador `;`, decimal com ponto, códigos `N`/`NE`/`S`/`SE` (SE = SUDESTE/CENTRO-OESTE), timestamp local de Brasília sem timezone (converter America/Sao_Paulo → UTC no parser).
- URL dos CSVs: `https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_{ANO}.csv`.

## Stack

Python 3.13 · uv · FastAPI · SQLAlchemy 2 async + asyncpg · Alembic · Postgres 16 · ARQ (worker + cron) · httpx · Docker Compose · pytest (+ pytest-asyncio, respx) · ruff · mypy (strict) · GitHub Actions.

Nota: ARQ requer Redis como broker — Redis entra no compose só como infraestrutura do worker (não como cache de aplicação).

## Estrutura do repo

```
insightpipe/
├── pyproject.toml            # uv, deps, ruff/mypy/pytest config
├── docker-compose.yml        # api, worker, postgres, redis
├── Dockerfile
├── .github/workflows/ci.yml  # ruff + mypy + pytest
├── alembic/                  # migrations
├── docs/superpowers/specs/   # spec deste design (commit inicial)
├── src/insightpipe/
│   ├── core/                 # config (pydantic-settings), db (engine/session), logging
│   ├── models/               # SQLAlchemy: LoadMeasurement, IngestionRun
│   ├── repositories/         # LoadMeasurementRepository, IngestionRunRepository
│   ├── ingestion/
│   │   ├── client.py         # ONSClient: CKAN discovery + download CSV (httpx, streaming)
│   │   ├── parser.py         # CSV → registros validados (puro, testável)
│   │   ├── service.py        # IngestionService: orquestra client→parser→upsert, registra run
│   │   └── backfill.py       # CLI: ingestão histórica (range de anos)
│   ├── api/                  # FastAPI app: /health, /ingestion/status, /ingestion/runs
│   └── worker/               # ARQ WorkerSettings + cron job diário
└── tests/
```

## Modelo de dados

**`load_measurements`** — dado bruto horário:
- `id` PK · `subsystem` (str curto: N/NE/S/SE) · `measured_at` (timestamptz, UTC) · `load_mwmed` (numeric) · `ingested_at`
- **Unique (subsystem, measured_at)** → upsert idempotente (`ON CONFLICT DO UPDATE`), pois a ONS revisa dados retroativamente.

**`ingestion_runs`** — auditoria de cada execução:
- `id` PK · `started_at` · `finished_at` · `status` (running/success/failed) · `trigger` (cron/backfill/manual) · `period_start`/`period_end` · `rows_upserted` · `error` (text nullable)

## Fluxo de ingestão

1. **Cron ARQ diário** (~13:00 UTC, após atualização ONS do meio-dia) dispara `ingest_latest`.
2. `ONSClient` consulta CKAN `package_show?id=curva-carga`, localiza o resource CSV do ano corrente, baixa via streaming.
3. `parser` valida e normaliza linhas (timestamps → UTC, carga → Decimal; linhas inválidas contadas e logadas, não abortam o lote).
4. Upsert em lote no Postgres; grava `ingestion_run` com contagens (sucesso ou falha com erro).
5. **Backfill**: comando one-shot que itera anos (default 2021→atual, configurável) usando o mesmo service — popular histórico para treino na Fase 2.

## API (Fase 1)

- `GET /health` — liveness + check de DB.
- `GET /ingestion/status` — última run + freshness (timestamp mais recente por subsistema).
- `GET /ingestion/runs?limit=N` — histórico de execuções.

## Passos de implementação (TDD por etapa)

1. **Bootstrap**: `git init`, uv + pyproject, ruff/mypy/pytest configurados, Dockerfile + docker-compose (postgres, redis), CI GitHub Actions, spec do design commitada em `docs/superpowers/specs/2026-07-03-insightpipe-fase1-design.md`.
2. **Core + models + migrations**: config, engine async, modelos, migration inicial Alembic.
3. **Parser** (TDD com fixtures de CSV real pequeno — baixar amostra do dataset e confirmar colunas antes).
4. **ONSClient** (TDD com respx mockando CKAN + S3).
5. **Repositories + upsert** (testes contra Postgres do compose).
6. **IngestionService** + registro de runs (TDD, client mockado).
7. **Backfill CLI**.
8. **API endpoints** (testes de contrato com httpx AsyncClient).
9. **Worker ARQ + cron** (teste do job; smoke manual via compose).
10. **Gates finais**: ruff + mypy + pytest verdes; README inicial (pitch, arquitetura, como rodar); PR da Fase 1.

## Verificação end-to-end

```bash
docker compose up -d
uv run alembic upgrade head
uv run python -m insightpipe.ingestion.backfill --from-year 2025   # popular dados reais
curl localhost:8000/ingestion/status                                # freshness por subsistema
curl localhost:8000/ingestion/runs                                   # run de backfill registrada
uv run pytest && uv run ruff check . && uv run mypy .
```

Critério de aceite da Fase 1: banco com histórico horário real da ONS (4 subsistemas), cron agendado no worker, endpoints de status respondendo, gates verdes, CI passando.

## Fora de escopo (fases futuras)

Features/treino (F2), `/predict` (F3), retreino + drift + Grafana (F4), deploy (F5). Sem auth, sem Redis-cache, sem Playwright nesta fase.
