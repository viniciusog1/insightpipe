from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from redis.asyncio import Redis

from insightpipe.api.routes import router
from insightpipe.core.cache import PredictionCache
from insightpipe.core.config import get_settings
from insightpipe.core.db import create_engine, create_session_factory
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
        try:
            yield
        finally:
            await redis.aclose()
            await engine.dispose()

    app = FastAPI(title="InsightPipe", version="0.1.0", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
