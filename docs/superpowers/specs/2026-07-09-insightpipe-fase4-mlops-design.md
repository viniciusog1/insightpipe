# InsightPipe — Fase 4: MLOps (retreino, promoção, drift, observabilidade)

## Contexto

Fases 1–3 entregaram o ciclo coleta → treino → serving: ingestão diária automatizada, 4 modelos Ridge versionados no registry e `POST /predict` com cache e hot-reload por versão. Fase 4 fecha o ciclo de vida do modelo: retreino recorrente com gate de qualidade, promoção controlada, medição contínua do erro real (drift) e observabilidade Prometheus/Grafana — o diferencial de MLOps do portfólio.

**Decisões (brainstorm com o usuário, 2026-07-09):**
1. **Promoção:** automática com guardrail — candidato promove só se bater o baseline naive E não regredir além da tolerância vs o modelo ativo; endpoint de promoção manual continua existindo como override.
2. **Drift:** erro realizado contínuo (backtest diário do modelo ativo contra o dado real que chegou) — não PSI/distribuição de inputs (falso-positivo fácil com 4 séries sazonais; pode entrar depois).
3. **Observabilidade:** `/metrics` na API + Prometheus e Grafana no compose com provisioning versionado (datasources + dashboard JSON). Sem Alertmanager.

## 1. Retreino agendado + promoção

### Registry (`repositories/model_versions.py`)
- `register(...)` ganha parâmetro `activate: bool = True` (default preserva comportamento atual do CLI de treino manual). Retreino agendado registra com `activate=False`.
- Novos métodos: `promote(subsystem, version)` (ativa a versão, desativa a anterior; erro se versão inexistente), `list_versions(subsystem | None, limit)`.

### Política de promoção (`ml/retraining.py`)
```
candidato promove automaticamente se:
  (a) candidate.test_mae < candidate.baseline_mae            # bate o naive na própria janela
  (b) candidate.test_mae <= active.test_mae * (1 + TOLERANCE)  # não regrediu além de 10%
sem modelo ativo → promove se (a).
senão → fica registrado inativo; log warning com métricas.
```
- `TOLERANCE = 0.10` em `Settings` (`INSIGHTPIPE_PROMOTION_TOLERANCE`).
- *Trade-off documentado:* `candidate.test_mae` e `active.test_mae` vêm de janelas de teste diferentes (o ativo é mais antigo). Comparação é aproximação deliberada — reavaliar o ativo na janela nova daria vazamento a favor dele (viu parte dela no treino). Degradação real é medida pelo job de avaliação contínua (§2).
- Worker: cron ARQ **semanal** (domingo 06:00 UTC, após a ingestão diária) `retrain_all` — itera subsistemas, continua em falha individual (padrão backfill), loga resultado por subsistema (promovido / segurado / falhou).

### API de modelos (`api/routes.py` + schemas)
- `GET /models?subsystem=SE&limit=20` → lista versões (versão, métricas, janela de dados, is_active, trained_at).
- `POST /models/{subsystem}/promote/{version}` → promoção manual (override do gate). 404 se não existir. Resposta: versão ativa nova. Predictor pega no request seguinte (hot-reload já existente).

## 2. Avaliação contínua / drift

### Tabela `model_evaluations` (migration 3)
- `id` PK · `subsystem` · `model_version` (int — versão avaliada) · `target_date` (date — dia avaliado) · `mae` / `mape` / `baseline_mae` (numeric) · `is_drift` (bool) · `created_at`
- Unique `(subsystem, target_date)` — reavaliação upserta (dado ONS revisa).

### Job (`ml/evaluation.py`)
- Cron **diário** (23:30 UTC, após as duas janelas de ingestão): para cada subsistema, escolhe o **dia-alvo D** = dia (UTC) mais recente com as 24 horas presentes na série. **Âncora** = última hora do dia D-1. Reconstrói features com a série truncada na âncora, prediz h+1..h+24 com o modelo ativo e compara com o real do dia D; MAE/MAPE + baseline naive (repetir as 24h do dia D-1).
- Grava `model_evaluations`; upsert por `(subsystem, target_date)`.
- **Drift**: `is_drift = mae > DRIFT_FACTOR × active.test_mae`, `DRIFT_FACTOR = 1.5` em Settings (`INSIGHTPIPE_DRIFT_FACTOR`). Drift → `logger.warning` + gauge no /metrics.
- Reusa `Predictor.predict_with`? Não — precisa de âncora no passado. Nova função pura: `evaluate_anchor(df, pipeline, anchor) -> (mae, mape, baseline_mae)` testável com séries sintéticas; job orquestra (carrega série, resolve âncora, grava).

## 3. Observabilidade

### `/metrics` (`core/metrics.py`, prometheus-client)
- `http_request_duration_seconds` (histogram, labels: rota, método, status).
- `predictions_total` (counter, labels: subsystem, cache=hit|miss).
- Gauges atualizados por collector custom no scrape (consulta leve ao banco): `data_freshness_hours{subsystem}`, `model_active_version{subsystem}`, `model_realized_mae{subsystem}` (última avaliação), `model_drift{subsystem}` (0/1).
- Middleware de latência na app; instrumentação do counter no `PredictionService`.

### Compose + provisioning
- Serviços `prometheus` (scrape da API a cada 15s) e `grafana` (admin/admin local) com volumes de provisioning versionados em `observability/`:
  - `observability/prometheus.yml`
  - `observability/grafana/provisioning/datasources/` — Prometheus + PostgreSQL (leitura direta para curvas)
  - `observability/grafana/provisioning/dashboards/insightpipe.json` — painéis: curva prevista × real (SQL em `model_evaluations` + `load_measurements`), MAE realizado vs test_mae, freshness, latência/predições do /predict, versão ativa.
- Portas: *revisado durante a implementação* — Prometheus **9091**, Grafana **3001** no host (9090/3000 ocupadas pelo StockGuardian local; parametrizadas via `INSIGHTPIPE_PROMETHEUS_PORT`/`INSIGHTPIPE_GRAFANA_PORT`).

## Tratamento de erros
- Retreino: falha em um subsistema não bloqueia os demais; *revisado durante a implementação* — falhas viram `RetrainOutcome(promoted=False, reason="error: …", version=0)` no retorno (visíveis a consumidores, não só em log), e o worker loga resumo por run (promoted/held/failed). Candidato ruim nunca promove sozinho.
- Worker: timezone pinado em UTC (`WorkerSettings.timezone`) — crons não dependem do TZ ambiente do host.
- Avaliação: subsistema sem dia completo/histórico → pula com log info (sem gravar lixo).
- Promoção manual de versão inexistente → 404; de versão já ativa → no-op idempotente (200).
- /metrics nunca derruba a API: collector de banco captura exceção e omite gauges (scrape parcial).

## Testes (TDD)
- Registry: `activate=False`, `promote`, `list_versions` (Postgres).
- Gate: promove quando passa (a)+(b); segura quando falha (b); promove primeiro modelo sem ativo; tolerância respeitada (unit, mocks/Postgres).
- `evaluate_anchor`: série sintética — MAE/MAPE/baseline correto, âncora respeitada (puro).
- Job de avaliação: grava linha, upsert em reexecução, drift flag com limiar (Postgres).
- API: GET /models, POST promote (200, 404, idempotente), contrato /predict inalterado.
- /metrics: retorna 200 com métricas esperadas após um /predict (contrato).
- Crons registrados no WorkerSettings (unit leve).

## Fora de escopo
PSI/distribuição de inputs · Alertmanager/alertas · retreino sob demanda via API · deploy (F5).
