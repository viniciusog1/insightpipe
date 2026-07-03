from datetime import UTC, datetime
from typing import Any

from insightpipe.ingestion.service import IngestionService
from insightpipe.models import IngestionTrigger


async def ingest_latest(ctx: dict[str, Any]) -> int:
    """Ingest the current year's file — picks up new hours and ONS revisions."""
    service: IngestionService = ctx["ingestion_service"]
    year = datetime.now(UTC).year
    return await service.ingest_year(year, trigger=IngestionTrigger.CRON)
