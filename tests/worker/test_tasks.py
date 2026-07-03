"""Cron task: ingest the current year's file with CRON trigger."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

from insightpipe.models import IngestionTrigger
from insightpipe.worker.tasks import ingest_latest


async def test_ingest_latest_ingests_current_year_with_cron_trigger() -> None:
    service = AsyncMock()
    service.ingest_year.return_value = 123

    upserted = await ingest_latest({"ingestion_service": service})

    current_year = datetime.now(UTC).year
    service.ingest_year.assert_awaited_once_with(current_year, trigger=IngestionTrigger.CRON)
    assert upserted == 123
