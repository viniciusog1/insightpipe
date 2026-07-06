# InsightPipe — Fase 2: Feature Engineering + Treino Offline

## Contexto

Fase 1 entregou ingestão + armazenamento: ~192k medições horárias de carga (MWmed) por subsistema (N, NE, S, SE), 2021→hoje, atualizadas diariamente por cron. Fase 2 constrói o primeiro modelo: prever a curva horária de carga das **próximas 24h por subsistema**, com artefatos versionados e registro consultável — base para o serving (Fase 3) e o retreino/promoção (Fase 4).

**Decisões (brainstorm com o usuário, 2026-07-03):**
1. **Formulação:** regressão direta multi-output — o modelo prevê o vetor completo de 24 valores (h+1…h+24) de uma vez. Sem acúmulo de erro recursivo; 1 artefato por subsistema; predição em uma chamada (bom para o `/predict` da Fase 3).
2. **Escopo:** 1 modelo por subsistema (4 artefatos). Séries com escalas muito diferentes (SE ~45 GW vs N ~8 GW); métricas interpretáveis por região.
3. **Registro:** tabela `model_versions` no Postgres + artefato `.joblib` no filesystem (`models/`, gitignored). Padrão MLOps desde já; Fases 3–4 consomem.

## Novas dependências

`pandas`, `scikit-learn`, `joblib`, `holidays` (feriados nacionais BR). Dev: `pandas-stubs` se necessário para mypy.

## Componentes (`src/insightpipe/ml/`)

### `dataset.py` — carga da série
- `load_series(session_factory, subsystem, start, end) -> pd.DataFrame` — série horária do Postgres, índice `DatetimeIndex` UTC, coluna `load_mwmed` (float).
- Reindex para grade horária completa; gaps ≤3h interpolados linearmente; gaps maiores permanecem NaN (janelas afetadas são descartadas na montagem de features).

### `features.py` — funções puras DataFrame → DataFrame
- **Lags:** 0–23h (recentes) + 24h, 48h, 168h. **Rolling:** média e desvio de 24h e 168h (calculados só com passado — `shift(1)` antes do rolling, sem vazamento).
  - *Revisado durante a implementação:* com lags só de 24h+, S e SE perdiam para o baseline naive — o preditor naive de `t+h` é `load(t+h-24)`, que corresponde aos lags 23..0. Com lags 0–23 cada saída do Ridge multi-output pode replicar e superar o naive; resultado: 4/4 subsistemas batem o baseline.
- **Calendário em hora local (America/Sao_Paulo):** hora como sin/cos, dia-da-semana, mês, flag de feriado nacional (`holidays.Brazil()`). Consumo segue o relógio local; conversão UTC→local só para gerar essas colunas.
- **Alvo:** `make_targets(df) -> DataFrame` com 24 colunas (`t_plus_1`…`t_plus_24`).
- `build_matrix(df) -> tuple[X, Y]`: alinha features e alvos, dropna. Determinístico e testável com séries sintéticas.

### `train.py` — treino + avaliação
- Split temporal: últimas 8 semanas = teste; resto = treino. Sem shuffle.
- Pipeline sklearn: `StandardScaler` + `Ridge` (multi-output nativo). v1 deliberadamente linear — foco no pipeline; HGB/boosting fica para evolução (Fase 4).
- Métricas no teste, por subsistema: MAE, RMSE, MAPE (agregadas nos 24 horizontes) + MAE por horizonte.
- **Baseline naive sazonal:** prever a carga de 24h atrás. Reportado lado a lado.
- **Critério de aceite: Ridge < baseline em MAE nos 4 subsistemas.**
- Artefato: `models/{subsystem}/v{NNNN}.joblib` (pipeline completo), SHA-256 registrado.

### Registry — `models/model_version.py` + `repositories/model_versions.py`
Migration 2: tabela `model_versions`:
- `id` PK · `subsystem` (str) · `version` (int, incremental por subsistema, unique together) · `trained_at` · `data_start`/`data_end` (janela de treino) · `test_mae` / `test_rmse` / `test_mape` / `baseline_mae` (numeric) · `metrics` (JSONB — detalhe por horizonte) · `artifact_path` (str) · `artifact_sha256` (str) · `is_active` (bool, default false — promoção é Fase 4; Fase 2 marca a mais recente como ativa ao registrar)
- `ModelVersionRepository`: `next_version(subsystem)`, `register(...)`, `latest_active(subsystem)`.

### CLI — `python -m insightpipe.ml.train`
- `--subsystem SE|N|NE|S|all` (default all), `--test-weeks 8`.
- Treina, imprime tabela métricas vs baseline, salva artefato, registra versão. Exit 1 se algum subsistema não bater o baseline.

## Fluxo

```
load_series (Postgres) → features/targets (pandas puro) → split temporal
  → fit StandardScaler+Ridge → métricas vs baseline naive
  → joblib dump + SHA-256 → INSERT model_versions
```

## Tratamento de erros
- Subsistema com menos de 26 semanas de dados (8 de teste + 18 de treino, mínimo p/ lag de 168h + rolling semanal): erro claro, sem artefato.
- Falha em um subsistema no `--subsystem all`: continua os demais, exit code ≠ 0 (mesmo padrão do backfill).
- Registro no banco só após artefato salvo com sucesso (ordem: dump → hash → insert).

## Testes (TDD)
- `features.py`: séries sintéticas — lags/rolling sem vazamento (valor da feature no tempo t não depende de t+1…), sin/cos, feriado conhecido (01/01), alvos alinhados.
- `dataset.py`: seed no Postgres de teste — reindex, interpolação ≤3h, gap longo vira NaN.
- `train.py`: série sintética com padrão diário forte — Ridge bate baseline; split respeita ordem temporal; artefato salvo e carregável (`joblib.load` → predict).
- Registry: repo contra Postgres (padrão Fase 1); versões incrementam por subsistema.
- CLI: smoke com banco de teste seedado.

## Fora de escopo (fases futuras)
`/predict` (F3) · retreino agendado, promoção de modelo, drift, Grafana (F4) · deploy (F5) · modelos não-lineares (HGB) — comparação fica para F4.
