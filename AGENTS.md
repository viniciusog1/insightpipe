# AGENTS.md — guia para agentes e sessões novas

Contexto mínimo para continuar este projeto do zero. O [README.md](README.md) cobre pitch,
arquitetura, status e como rodar — leia ele primeiro. Este arquivo cobre o que o README
não diz: metodologia, convenções, estado do roadmap e pendências.

## O que é

Projeto de portfólio (transição back-end Python → ML Engineer): pipeline completo de ML em
produção sobre dados reais de carga elétrica do Brasil (ONS). Coleta → armazena → treina →
serve → retreina → observa.

## Estado do roadmap

| Fase | Escopo | Status |
|---|---|---|
| F1 | Ingestão ONS + Postgres + API de status + cron | ✅ (direto na main) |
| F2 | Features + treino Ridge multi-output + registry | ✅ PR #1 |
| F3 | `POST /predict` + cache Redis + hot-reload | ✅ PR #2 |
| F4 | Retreino com gate + avaliação/drift + Prometheus/Grafana | ✅ PR #3 |
| **F5** | **Deploy em cloud gratuita (Fly.io/Railway/Render), link vivo** | **⬜ próxima** |

Cada fase segue o mesmo ciclo: **brainstorm (decisões com o usuário) → spec → plan →
implementação TDD → PR → merge pelo usuário**. Specs e plans das fases anteriores estão em
[docs/superpowers/specs/](docs/superpowers/specs/) e [docs/superpowers/plans/](docs/superpowers/plans/) —
são a melhor fonte de contexto sobre decisões e trade-offs já tomados.

## Convenções inegociáveis

- **Commits só com a identidade do usuário** (`Vinícius Oliveira <viniciusog1010@gmail.com>`,
  já no git config local). **Sem trailer `Co-Authored-By`, sem atribuição a IA.**
- **TDD estrito**: teste primeiro, RED confirmado, depois implementação.
- **Gates antes de todo commit** (todos precisam passar):
  ```bash
  set -o pipefail
  uv run ruff format . && uv run ruff check . && uv run mypy && uv run pytest -q
  ```
  (104 testes atualmente; suíte usa Postgres/Redis reais — containers precisam estar de pé.)
- Merge de PR é **decisão do usuário**, com merge commit (não squash).
- Código/commits em inglês; specs/discussão em português.

## Ambiente local (gotchas)

- Portas deslocadas para não colidir com o StockGuardian local:
  Postgres **5433**, Redis **6380**, Prometheus **9091**, Grafana **3001** (via `.env` /
  env vars `INSIGHTPIPE_*_PORT`). CI usa portas padrão.
- Testes usam bancos dedicados: `INSIGHTPIPE_TEST_DATABASE_URL` (default
  `...5433/insightpipe_test`) e Redis db 15 — nunca tocam o banco dev.
- Banco dev populado: ~192k medições (backfill 2021→hoje). Se o `/predict` der 404
  "no usable data", rode `uv run python -m insightpipe.ingestion.backfill --from-year 2026`
  (lookback do serving é 15 dias).
- **Docker Desktop desta máquina cai com frequência** (4 quedas em uma sessão). Se comandos
  de DB falharem com connection refused, cheque `docker info` antes de debugar código.

## Pendências conhecidas (não bloqueantes, herdadas de reviews)

- Validar visualmente o dashboard Grafana (`http://localhost:3001`, admin/admin) — foi
  provisionado e validado via API, nunca aberto no browser.
- `POST /models/.../promote` é a única rota mutante e comita na própria rota; se surgir
  segunda rota de escrita, extrair um padrão de sessão-de-escrita (equivalente API do
  `session_scope`).
- Campos `Decimal` de `GET /models` serializam como string JSON (lossless, mas inconsistente
  com `load_mwmed: float` do `/predict`).
- `SUBSYSTEMS` definido em `ml/retraining.py` e duplicado em `ml/train_cli.py`/`ml/evaluation.py`.
- Lookup de feriados em `ml/features.py` é o custo dominante do `build_matrix` (~140ms em
  190k linhas) — só importa se treino virar loop (CV/search).
- Pin `numpy<2.5` (joblib 1.5.3 incompatível) — revisar quando joblib atualizar.

## Fase 5 — o que precisa decidir no brainstorm

Plataforma (Fly.io vs Railway vs Render), o que sobe (API + worker + Postgres + Redis
gerenciados?), como popular dados/modelos no primeiro deploy (backfill + treino via release
command?), secrets, e se Prometheus/Grafana entram no deploy ou ficam local-only. Link vivo
no README é o critério de aceite do roadmap original.
