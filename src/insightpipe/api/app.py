from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from insightpipe.api.routes import router
from insightpipe.core.db import create_engine, create_session_factory


def create_app(database_url: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(database_url)
        app.state.session_factory = create_session_factory(engine)
        try:
            yield
        finally:
            await engine.dispose()

    app = FastAPI(title="InsightPipe", version="0.1.0", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
