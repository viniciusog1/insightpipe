"""/metrics contract: counters, histograms and DB-backed gauges."""

from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.ml.test_predictor_loading import _register_artifact
from tests.ml.test_predictor_predict import _seed_recent


async def test_metrics_exposes_request_and_prediction_metrics(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _seed_recent(session_factory)
    await _register_artifact(session_factory, tmp_path)
    await api_client.post("/predict", json={"subsystem": "SE"})  # miss
    await api_client.post("/predict", json={"subsystem": "SE"})  # hit

    response = await api_client.get("/metrics")

    assert response.status_code == 200
    text = response.text
    assert 'predictions_total{cache="miss",subsystem="SE"} 1.0' in text
    assert 'predictions_total{cache="hit",subsystem="SE"} 1.0' in text
    assert "http_request_duration_seconds_bucket" in text
    assert 'data_freshness_hours{subsystem="SE"}' in text
    assert 'model_active_version{subsystem="SE"} 1.0' in text


async def test_metrics_works_with_empty_database(api_client: httpx.AsyncClient) -> None:
    response = await api_client.get("/metrics")

    assert response.status_code == 200  # DB gauges simply absent/zero, no crash
