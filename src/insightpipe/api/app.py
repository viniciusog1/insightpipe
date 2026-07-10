import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from redis.asyncio import Redis

from insightpipe.api.routes import router
from insightpipe.core.cache import PredictionCache
from insightpipe.core.config import get_settings
from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.core.metrics import AppMetrics
from insightpipe.ml.predictor import Predictor


def create_app(database_url: str | None = None, redis_url: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(database_url)
        session_factory = create_session_factory(engine)
        redis = Redis.from_url(redis_url or get_settings().redis_url)
        app.state.session_factory = session_factory
        app.state.predictor = Predictor(session_factory)
        app.state.prediction_cache = PredictionCache(redis)
        app.state.metrics = AppMetrics()
        try:
            yield
        finally:
            await redis.aclose()
            await engine.dispose()

    app = FastAPI(title="InsightPipe", version="0.1.0", lifespan=lifespan)
    app.include_router(router)

    @app.middleware("http")
    async def _time_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        status = "500"  # observed even when call_next raises (uncaught bug path)
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            # route template, not raw path: /models/{subsystem}/promote/{version}
            # would otherwise mint one label per URL (unbounded cardinality)
            route = request.scope.get("route")
            path = getattr(route, "path", request.url.path)
            request.app.state.metrics.request_duration.labels(
                method=request.method, path=path, status=status
            ).observe(time.perf_counter() - start)

    return app


app = create_app()
