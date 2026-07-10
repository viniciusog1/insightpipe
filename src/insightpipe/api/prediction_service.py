"""Orchestrates one /predict call: registry -> freshness -> cache -> inference."""

from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.api.schemas import PredictionPoint, PredictResponse
from insightpipe.core.cache import PredictionCache
from insightpipe.core.metrics import AppMetrics
from insightpipe.ml.predictor import NoDataError, Predictor
from insightpipe.repositories.load_measurements import LoadMeasurementRepository


class PredictionService:
    def __init__(
        self,
        predictor: Predictor,
        cache: PredictionCache,
        session_factory: async_sessionmaker[AsyncSession],
        metrics: AppMetrics,
    ) -> None:
        self._predictor = predictor
        self._cache = cache
        self._session_factory = session_factory
        self._metrics = metrics

    async def predict(self, subsystem: str) -> PredictResponse:
        """Raises ModelNotAvailableError / NoDataError; route maps them to HTTP."""
        version, pipeline = await self._predictor.get_active_pipeline(subsystem)

        async with self._session_factory() as session:
            freshness = await LoadMeasurementRepository(session).latest_measured_at()
        latest = freshness.get(subsystem)
        if latest is None:
            raise NoDataError(f"no data for subsystem {subsystem}")

        key = f"pred:{subsystem}:v{version}:{latest.isoformat()}"
        if (hit := await self._cache.get(key)) is not None:
            self._metrics.predictions.labels(subsystem=subsystem, cache="hit").inc()
            return PredictResponse.model_validate(hit).model_copy(update={"cached": True})

        result = await self._predictor.predict_with(subsystem, version=version, pipeline=pipeline)

        now = datetime.now(UTC)
        response = PredictResponse(
            subsystem=result.subsystem,
            model_version=result.model_version,
            base_time=result.base_time,
            data_lag_hours=int((now - result.base_time).total_seconds() // 3600),
            generated_at=now,
            cached=False,
            predictions=[
                PredictionPoint(
                    timestamp=result.base_time + timedelta(hours=h + 1),
                    load_mwmed=round(value, 3),
                )
                for h, value in enumerate(result.values)
            ],
        )
        await self._cache.set(key, response.model_dump(mode="json"))
        self._metrics.predictions.labels(subsystem=subsystem, cache="miss").inc()
        return response
