"""Serve predictions from the active registered model per subsystem."""

import hashlib
import io
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import joblib
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.ml.dataset import load_series
from insightpipe.ml.features import build_features
from insightpipe.repositories.model_versions import ModelVersionRepository

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 15  # 168h lag + rolling(168).shift(1) need 169h; 15d covers gaps


class ModelNotAvailableError(Exception):
    pass


class ArtifactIntegrityError(Exception):
    pass


class NoDataError(Exception):
    pass


@dataclass(frozen=True)
class PredictionResult:
    subsystem: str
    model_version: int
    base_time: datetime
    values: list[float]  # 24 hourly values for base_time+1h .. base_time+24h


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

    async def predict(self, subsystem: str) -> PredictionResult:
        version, pipeline = await self.get_active_pipeline(subsystem)
        return await self.predict_with(subsystem, version=version, pipeline=pipeline)

    async def predict_with(
        self, subsystem: str, *, version: int, pipeline: Any
    ) -> PredictionResult:
        start = datetime.now(UTC) - timedelta(days=LOOKBACK_DAYS)
        df = await load_series(self._session_factory, subsystem, start=start)
        x = build_features(df)  # safe on empty input; returns empty frame
        if x.empty:
            raise NoDataError(f"no usable data for subsystem {subsystem}")

        latest = x.tail(1)
        values = pipeline.predict(latest)[0]
        base_time = cast(pd.Timestamp, latest.index[-1]).to_pydatetime()
        return PredictionResult(
            subsystem=subsystem,
            model_version=version,
            base_time=base_time,
            values=[float(v) for v in values],
        )
