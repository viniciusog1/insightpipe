# InsightPipe — Fase 3: Serviço de Predição

## Contexto

Fases 1–2 entregaram ingestão contínua (~192k medições, cron diário) e 4 modelos Ridge multi-output versionados no registry (`model_versions`), todos batendo o baseline naive. Fase 3 expõe as predições: `POST /predict` responde a curva horária das próximas 24h por subsistema, com cache e contrato estável — o core de model serving do projeto.

**Decisões (brainstorm com o usuário, 2026-07-08):**
1. **Contrato:** `POST /predict` com body `{"subsystem": "SE"}` (Literal N/NE/S/SE). Resposta: 24 pontos `{timestamp, load_mwmed}` + metadados (`model_version`, `base_time`, `data_lag_hours`, `generated_at`, `cached`).
2. **Cache:** Redis (já no compose como broker ARQ). Key determinística `pred:{subsystem}:v{version}:{base_time_iso}`, TTL 1h. Predição só muda com dado novo ou modelo novo.
3. **Dado atrasado (ONS publica com dias de lag):** sempre prever as 24h seguintes ao último dado disponível (`base_time`) e expor `data_lag_hours` — cliente decide o que fazer com staleness. Sem threshold de recusa.

## Contrato

```
POST /predict
body:    {"subsystem": "SE"}
200:     {
  "subsystem": "SE",
  "model_version": 2,
  "base_time": "2026-06-30T02:00:00Z",
  "data_lag_hours": 154,
  "generated_at": "2026-07-08T12:00:00Z",
  "cached": false,
  "predictions": [{"timestamp": "2026-06-30T03:00:00Z", "load_mwmed": 41048.5}, … 24 itens]
}
422:     subsystem fora de N/NE/S/SE (validação Pydantic)
404:     sem modelo ativo para o subsistema, OU sem dados no banco
```

`predictions[i].timestamp = base_time + (i+1) horas`. Valores arredondados a 3 casas (mesma precisão do banco).

## Componentes

### `ml/predictor.py` — `Predictor`
- Cache in-process `{subsystem: (version, pipeline)}`.
- Por request: `latest_active(subsystem)` (query leve). Versão igual → usa pipeline em memória. Versão nova/primeira → `joblib.load(artifact_path)` com verificação do SHA-256 registrado (mismatch → erro, não serve artefato corrompido).
- Sem modelo ativo → `ModelNotAvailableError` (rota converte em 404).
- Pega promoção de modelo (F4) automaticamente, sem restart.

### Montagem de features no serving — `ml/predictor.py`
- `load_series(session_factory, subsystem, start=agora-15d)` → últimas ~360h (168h de lag + rolling 168 com shift(1) exigem 169h; 15 dias dá folga p/ gaps).
- *Revisado durante a implementação:* `build_matrix` do treino dropa as últimas 24 linhas (targets futuros = NaN) — serving usaria base_time 24h defasado. Extraído `build_features(df) -> X` (mesmo pipeline de features, sem exigir targets); `build_matrix` passa a reusá-lo (equivalência provada nos testes). **Última linha válida de X** é o vetor de entrada; seu índice = `base_time`. Gap recente >3h → base_time recua naturalmente (dropna).
- Zero código de feature novo → sem training/serving skew.
- Menos de 1 linha válida (dados insuficientes) → `NoDataError` → 404.

### `core/cache.py` — cache Redis
- Cliente `redis.asyncio` criado no lifespan da app (url de `Settings.redis_url`), fechado no shutdown.
- `get_cached(key) -> dict | None` / `set_cached(key, value, ttl=3600)`. Valor = JSON da resposta completa.
- Key: *revisado durante a implementação* — `pred:{subsystem}:v{version}:{max(measured_at)_iso}` (freshness via consulta leve `latest_measured_at`, ANTES de carregar série/montar features — o hit economiza o trabalho todo, não só o predict). Determinismo preservado: key muda só com dado novo ou modelo novo; base_time derivado das features pode recuar com gap recente, mas é função determinística do mesmo estado de dados.
- Redis indisponível → log warning e segue sem cache (predição não pode cair por causa do cache).
- Resposta marca `cached: true` quando veio do Redis.

### Rota — `api/routes.py` + `api/schemas.py`
- `PredictRequest` (Literal), `PredictionPoint`, `PredictResponse`.
- Fluxo: valida → resolve modelo ativo (versão) → monta base_time via features → checa cache → miss: prediz, salva cache → responde.
- Dependências: *revisado durante a implementação* — orquestração extraída para `api/prediction_service.py` (`PredictionService`), injetada na rota via `PredictionServiceDep` (padrão `Depends` de `api/deps.py`); rota fica fina (mapeia exceções de domínio → HTTP). `Predictor.predict_with(version, pipeline)` evita consulta duplicada ao registry.

## Fluxo

```
POST /predict → latest_active (Postgres) → load_series (15d) → build_matrix → base_time
  → cache lookup (Redis)  ── hit → resposta (cached=true)
  └─ miss → pipeline.predict(X[-1]) → 24 pontos → cache set (TTL 1h) → resposta
```

Nota de ordem: o lookup de cache precisa de `version` + `base_time`, então a consulta ao registry e a montagem de features acontecem antes do cache — o que o cache economiza é o `predict` e a serialização, e mantém a key sempre correta (nunca serve predição de modelo/dado antigo).

## Tratamento de erros
- Subsystem inválido → 422 (Pydantic).
- Sem modelo ativo → 404 `{"detail": "no active model for subsystem X"}`.
- Sem dados / insuficientes → 404 `{"detail": "no data for subsystem X"}`.
- SHA-256 do artefato não bate → 500 com log claro (corrupção não é caso de fallback silencioso).
- Redis fora → predição segue sem cache (warning no log).

## Testes (TDD)
- **Predictor** (unit + Postgres): carrega modelo ativo, reusa em memória na mesma versão, recarrega quando versão nova é registrada, SHA mismatch → erro, sem modelo → `ModelNotAvailableError`.
- **Cache** (Redis real, db 15, flush por teste): get/set roundtrip, TTL setado, Redis fora → degrada sem exceção.
- **Contrato** (httpx AsyncClient, DB seedado com série sintética + modelo treinado em `tmp_path` registrado): 200 com 24 pontos e timestamps horários a partir de base_time+1h; 422; 404 sem modelo; 404 sem dado; segunda chamada → `cached: true`; após registrar modelo novo → `model_version` da resposta muda.
- **Infra:** Redis de teste = mesmo container, db 15 (`INSIGHTPIPE_TEST_REDIS_URL`, default `redis://localhost:6380/15`). CI ganha service redis (imagem redis:7-alpine, porta 6379).

## Fora de escopo (fases futuras)
Métricas Prometheus/latência e drift (F4) · retreino agendado e endpoint de promoção (F4) · batch predict · auth · deploy (F5).
