"""Model management endpoints."""

from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.ml.test_predictor_loading import _register_artifact


async def test_list_models(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _register_artifact(session_factory, tmp_path)
    await _register_artifact(session_factory, tmp_path)

    response = await api_client.get("/models", params={"subsystem": "SE"})

    assert response.status_code == 200
    body = response.json()
    assert [m["version"] for m in body] == [2, 1]
    assert body[0]["is_active"] is True
    assert body[0]["test_mae"] is not None


async def test_promote_older_version(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _register_artifact(session_factory, tmp_path)
    await _register_artifact(session_factory, tmp_path)

    response = await api_client.post("/models/SE/promote/1")

    assert response.status_code == 200
    assert response.json()["version"] == 1
    assert response.json()["is_active"] is True

    listing = await api_client.get("/models", params={"subsystem": "SE"})
    active = [m for m in listing.json() if m["is_active"]]
    assert [m["version"] for m in active] == [1]


async def test_promote_unknown_version_is_404(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _register_artifact(session_factory, tmp_path)

    response = await api_client.post("/models/SE/promote/99")

    assert response.status_code == 404


async def test_promote_active_version_is_idempotent_200(
    api_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> None:
    await _register_artifact(session_factory, tmp_path)  # v1 active

    response = await api_client.post("/models/SE/promote/1")

    assert response.status_code == 200
    assert response.json()["is_active"] is True
