from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.api.prediction_service import PredictionService
from insightpipe.core.metrics import AppMetrics


def get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    return factory


async def get_session(
    factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_session_factory)],
) -> AsyncIterator[AsyncSession]:
    async with factory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_metrics(request: Request) -> AppMetrics:
    metrics: AppMetrics = request.app.state.metrics
    return metrics


MetricsDep = Annotated[AppMetrics, Depends(get_metrics)]


def get_prediction_service(request: Request) -> PredictionService:
    return PredictionService(
        predictor=request.app.state.predictor,
        cache=request.app.state.prediction_cache,
        session_factory=request.app.state.session_factory,
        metrics=request.app.state.metrics,
    )


PredictionServiceDep = Annotated[PredictionService, Depends(get_prediction_service)]
