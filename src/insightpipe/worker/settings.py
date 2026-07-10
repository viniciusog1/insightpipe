from datetime import UTC
from typing import Any, ClassVar

import httpx
from arq import cron
from arq.connections import RedisSettings
from arq.cron import CronJob

from insightpipe.core.config import get_settings
from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.ingestion.client import ONSClient
from insightpipe.ingestion.service import IngestionService
from insightpipe.worker.tasks import evaluate_models, ingest_latest, retrain_models


async def startup(ctx: dict[str, Any]) -> None:
    engine = create_engine()
    http = httpx.AsyncClient(timeout=httpx.Timeout(120.0))
    session_factory = create_session_factory(engine)
    ctx["engine"] = engine
    ctx["http"] = http
    ctx["session_factory"] = session_factory
    ctx["ingestion_service"] = IngestionService(
        client=ONSClient(http),
        session_factory=session_factory,
    )


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["http"].aclose()
    await ctx["engine"].dispose()


class WorkerSettings:
    functions: ClassVar = [ingest_latest, retrain_models, evaluate_models]
    # ONS publishes updates at 12h and 19h Brasília (15h/22h UTC); run after both.
    cron_jobs: ClassVar[list[CronJob]] = [
        cron(ingest_latest, hour={16, 23}, minute=0, run_at_startup=False),
        # arq weekday: 0=Monday..6=Sunday (same as datetime.weekday()) -> 6 = Sunday.
        cron(retrain_models, weekday=6, hour=6, minute=0, run_at_startup=False),
        cron(evaluate_models, hour=23, minute=30, run_at_startup=False),
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    # cron hours above are UTC; without this arq uses the host's ambient timezone
    timezone = UTC
