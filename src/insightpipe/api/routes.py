from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, HTTPException, Query, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.api.deps import SessionDep
from insightpipe.api.schemas import (
    HealthResponse,
    IngestionRunOut,
    IngestionStatusResponse,
    PredictionPoint,
    PredictRequest,
    PredictResponse,
)
from insightpipe.core.cache import PredictionCache
from insightpipe.ml.predictor import ModelNotAvailableError, NoDataError, Predictor
from insightpipe.repositories.ingestion_runs import IngestionRunRepository
from insightpipe.repositories.load_measurements import LoadMeasurementRepository

router = APIRouter()


@router.get("/health")
async def health(session: SessionDep) -> HealthResponse:
    await session.execute(text("SELECT 1"))
    return HealthResponse(status="ok", database=True)


@router.get("/ingestion/status")
async def ingestion_status(session: SessionDep) -> IngestionStatusResponse:
    runs = await IngestionRunRepository(session).list_recent(limit=1)
    freshness = await LoadMeasurementRepository(session).latest_measured_at()
    last_run = IngestionRunOut.model_validate(runs[0]) if runs else None
    return IngestionStatusResponse(last_run=last_run, freshness=freshness)


@router.get("/ingestion/runs")
async def ingestion_runs(
    session: SessionDep, limit: int = Query(default=20, ge=1, le=100)
) -> list[IngestionRunOut]:
    runs = await IngestionRunRepository(session).list_recent(limit=limit)
    return [IngestionRunOut.model_validate(run) for run in runs]


@router.post("/predict")
async def predict(body: PredictRequest, request: Request) -> PredictResponse:
    predictor: Predictor = request.app.state.predictor
    cache: PredictionCache = request.app.state.prediction_cache
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory

    try:
        version, _ = await predictor.get_active_pipeline(body.subsystem)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    async with session_factory() as session:
        freshness = await LoadMeasurementRepository(session).latest_measured_at()
    latest = freshness.get(body.subsystem)
    if latest is None:
        raise HTTPException(status_code=404, detail=f"no data for subsystem {body.subsystem}")

    key = f"pred:{body.subsystem}:v{version}:{latest.isoformat()}"
    if (hit := await cache.get(key)) is not None:
        return PredictResponse(**{**hit, "cached": True})

    try:
        result = await predictor.predict(body.subsystem)
    except NoDataError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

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
    await cache.set(key, response.model_dump(mode="json"))
    return response
