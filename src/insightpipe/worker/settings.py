from typing import Any, ClassVar

import httpx
from arq import cron
from arq.connections import RedisSettings
from arq.cron import CronJob

from insightpipe.core.config import get_settings
from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.ingestion.client import ONSClient
from insightpipe.ingestion.service import IngestionService
from insightpipe.worker.tasks import ingest_latest


async def startup(ctx: dict[str, Any]) -> None:
    engine = create_engine()
    http = httpx.AsyncClient(timeout=httpx.Timeout(120.0))
    ctx["engine"] = engine
    ctx["http"] = http
    ctx["ingestion_service"] = IngestionService(
        client=ONSClient(http),
        session_factory=create_session_factory(engine),
    )


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["http"].aclose()
    await ctx["engine"].dispose()


class WorkerSettings:
    functions: ClassVar = [ingest_latest]
    # ONS publishes updates at 12h and 19h Brasília (15h/22h UTC); run after both.
    cron_jobs: ClassVar[list[CronJob]] = [
        cron(ingest_latest, hour={16, 23}, minute=0, run_at_startup=False)
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
