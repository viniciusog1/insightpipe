"""Serve predictions from the active registered model per subsystem."""

import hashlib
import io
import logging
from pathlib import Path
from typing import Any

import joblib
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.repositories.model_versions import ModelVersionRepository

logger = logging.getLogger(__name__)


class ModelNotAvailableError(Exception):
    pass


class ArtifactIntegrityError(Exception):
    pass


class NoDataError(Exception):
    pass


class Predictor:
    """Loads active pipelines lazily and reloads when a new version is promoted."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._pipelines: dict[str, tuple[int, Any]] = {}

    async def get_active_pipeline(self, subsystem: str) -> tuple[int, Any]:
        async with self._session_factory() as session:
            model = await ModelVersionRepository(session).latest_active(subsystem)
        if model is None:
            raise ModelNotAvailableError(f"no active model for subsystem {subsystem}")

        cached = self._pipelines.get(subsystem)
        if cached is not None and cached[0] == model.version:
            return cached

        try:
            data = Path(model.artifact_path).read_bytes()  # noqa: ASYNC240 (small artifact, offline-style load)
        except OSError as exc:
            logger.error("cannot read artifact for %s v%d: %s", subsystem, model.version, exc)
            raise ArtifactIntegrityError(
                f"artifact missing or unreadable for {subsystem} v{model.version}"
            ) from exc
        if hashlib.sha256(data).hexdigest() != model.artifact_sha256:
            logger.error(
                "artifact SHA-256 mismatch for %s v%d at %s",
                subsystem,
                model.version,
                model.artifact_path,
            )
            raise ArtifactIntegrityError(
                f"artifact SHA-256 mismatch for {subsystem} v{model.version}"
            )
        pipeline = joblib.load(io.BytesIO(data))
        self._pipelines[subsystem] = (model.version, pipeline)
        logger.info("loaded model %s v%d", subsystem, model.version)
        return self._pipelines[subsystem]
