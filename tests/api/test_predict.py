"""Contract tests for POST /predict against real Postgres + Redis."""

from datetime import datetime, timedelta
from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.ml.test_predictor_loading import _register_artifact
from tests.ml.test_predictor_predict import _seed_recent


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


async def test_short_history_is_404_no_usable_data(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    # data exists (freshness ok) but < 169h of history: features empty -> NoDataError branch
    await _seed_recent(session_factory, hours=48)
    await _register_artifact(session_factory, tmp_path)

    response = await api_client.post("/predict", json={"subsystem": "SE"})

    assert response.status_code == 404
    assert "no usable data" in response.json()["detail"]
