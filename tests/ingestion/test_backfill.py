"""Backfill: iterate years through the service, keep going when one year fails."""

from unittest.mock import AsyncMock, call

from insightpipe.ingestion.backfill import run_backfill
from insightpipe.models import IngestionTrigger


async def test_backfills_year_range_in_order() -> None:
    service = AsyncMock()
    service.ingest_year.return_value = 100

    summary = await run_backfill(service, from_year=2024, to_year=2026)

    assert service.ingest_year.await_args_list == [
        call(2024, trigger=IngestionTrigger.BACKFILL),
        call(2025, trigger=IngestionTrigger.BACKFILL),
        call(2026, trigger=IngestionTrigger.BACKFILL),
    ]
    assert summary.years_ok == [2024, 2025, 2026]
    assert summary.years_failed == []
    assert summary.rows_upserted == 300


async def test_continues_after_single_year_failure() -> None:
    service = AsyncMock()
    service.ingest_year.side_effect = [50, RuntimeError("boom"), 70]

    summary = await run_backfill(service, from_year=2024, to_year=2026)

    assert summary.years_ok == [2024, 2026]
    assert summary.years_failed == [2025]
    assert summary.rows_upserted == 120
