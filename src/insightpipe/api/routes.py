import logging
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Query, Request, Response
from sqlalchemy import text

from insightpipe.api.deps import PredictionServiceDep, SessionDep
from insightpipe.api.schemas import (
    HealthResponse,
    IngestionRunOut,
    IngestionStatusResponse,
    ModelVersionOut,
    PredictRequest,
    PredictResponse,
    Subsystem,
)
from insightpipe.core.metrics import AppMetrics
from insightpipe.ml.predictor import ModelNotAvailableError, NoDataError
from insightpipe.ml.retraining import SUBSYSTEMS
from insightpipe.repositories.ingestion_runs import IngestionRunRepository
from insightpipe.repositories.load_measurements import LoadMeasurementRepository
from insightpipe.repositories.model_evaluations import ModelEvaluationRepository
from insightpipe.repositories.model_versions import (
    ModelVersionNotFoundError,
    ModelVersionRepository,
)

logger = logging.getLogger(__name__)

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
async def predict(body: PredictRequest, service: PredictionServiceDep) -> PredictResponse:
    try:
        return await service.predict(body.subsystem)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NoDataError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/models")
async def list_models(
    session: SessionDep,
    subsystem: Subsystem | None = Query(default=None),  # noqa: B008 (Literal, ruff quirk)
    limit: int = Query(default=50, ge=1, le=200),
) -> list[ModelVersionOut]:
    versions = await ModelVersionRepository(session).list_versions(subsystem, limit=limit)
    return [ModelVersionOut.model_validate(v) for v in versions]


@router.post("/models/{subsystem}/promote/{version}")
async def promote_model(subsystem: Subsystem, version: int, session: SessionDep) -> ModelVersionOut:
    try:
        promoted = await ModelVersionRepository(session).promote(subsystem, version)
        await session.commit()
    except ModelVersionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ModelVersionOut.model_validate(promoted)


@router.get("/metrics")
async def metrics(request: Request, session: SessionDep) -> Response:
    m: AppMetrics = request.app.state.metrics
    try:
        freshness = await LoadMeasurementRepository(session).latest_measured_at()
        now = datetime.now(UTC)
        for subsystem, latest in freshness.items():
            m.data_freshness_hours.labels(subsystem=subsystem).set(
                (now - latest).total_seconds() / 3600
            )
        versions_repo = ModelVersionRepository(session)
        evals_repo = ModelEvaluationRepository(session)
        for subsystem in SUBSYSTEMS:
            active = await versions_repo.latest_active(subsystem)
            if active is not None:
                m.model_active_version.labels(subsystem=subsystem).set(active.version)
            evaluation = await evals_repo.latest(subsystem)
            if evaluation is not None:
                m.model_realized_mae.labels(subsystem=subsystem).set(float(evaluation.mae))
                m.model_drift.labels(subsystem=subsystem).set(1.0 if evaluation.is_drift else 0.0)
    except Exception:
        logger.warning("metrics DB gauges unavailable", exc_info=True)
    return Response(content=m.render(), media_type="text/plain; version=0.0.4")
