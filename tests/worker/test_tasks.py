"""Cron tasks: ingestion, weekly retraining, and daily evaluation."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

from insightpipe.models import IngestionTrigger
from insightpipe.worker.settings import WorkerSettings
from insightpipe.worker.tasks import evaluate_models, ingest_latest, retrain_models


async def test_ingest_latest_ingests_current_year_with_cron_trigger() -> None:
    service = AsyncMock()
    service.ingest_year.return_value = 123

    upserted = await ingest_latest({"ingestion_service": service})

    current_year = datetime.now(UTC).year
    service.ingest_year.assert_awaited_once_with(current_year, trigger=IngestionTrigger.CRON)
    assert upserted == 123


async def test_retrain_models_delegates_to_retrain_all() -> None:
    ctx = {"session_factory": AsyncMock()}
    with patch("insightpipe.worker.tasks.retrain_all", new=AsyncMock(return_value=[])) as mock:
        await retrain_models(ctx)

    mock.assert_awaited_once_with(ctx["session_factory"])


async def test_evaluate_models_delegates_with_settings_drift_factor() -> None:
    ctx = {"session_factory": AsyncMock()}
    with patch("insightpipe.worker.tasks.evaluate_all", new=AsyncMock(return_value=[])) as mock:
        await evaluate_models(ctx)

    assert mock.await_count == 1
    assert mock.await_args.kwargs["drift_factor"] == 1.5


def test_worker_schedules_three_cron_jobs() -> None:
    jobs = {job.coroutine.__name__: job for job in WorkerSettings.cron_jobs}
    assert set(jobs) == {"ingest_latest", "retrain_models", "evaluate_models"}

    assert jobs["ingest_latest"].hour == {16, 23}
    assert jobs["ingest_latest"].weekday is None  # daily
    assert (jobs["retrain_models"].weekday, jobs["retrain_models"].hour) == (6, 6)  # sunday
    assert (jobs["evaluate_models"].hour, jobs["evaluate_models"].minute) == (23, 30)
    assert jobs["evaluate_models"].weekday is None  # daily


def test_worker_pins_utc_timezone() -> None:
    from datetime import UTC

    assert WorkerSettings.timezone is UTC
