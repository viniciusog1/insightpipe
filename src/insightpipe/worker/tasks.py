from datetime import UTC, datetime
from typing import Any

from insightpipe.core.config import get_settings
from insightpipe.ingestion.service import IngestionService
from insightpipe.ml.evaluation import evaluate_all
from insightpipe.ml.retraining import retrain_all
from insightpipe.models import IngestionTrigger


async def ingest_latest(ctx: dict[str, Any]) -> int:
    """Ingest the current year's file — picks up new hours and ONS revisions."""
    service: IngestionService = ctx["ingestion_service"]
    year = datetime.now(UTC).year
    return await service.ingest_year(year, trigger=IngestionTrigger.CRON)


async def retrain_models(ctx: dict[str, Any]) -> int:
    """Weekly retraining with promotion gate."""
    results = await retrain_all(ctx["session_factory"])
    return sum(1 for r in results if r.promoted)


async def evaluate_models(ctx: dict[str, Any]) -> int:
    """Daily realized-error backtest of active models."""
    results = await evaluate_all(ctx["session_factory"], drift_factor=get_settings().drift_factor)
    return len(results)
