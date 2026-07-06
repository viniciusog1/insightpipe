"""CLI orchestration: trains requested subsystems, continues on failure."""

from unittest.mock import AsyncMock, patch

from insightpipe.ml.train import NotEnoughDataError, TrainOutcome
from insightpipe.ml.train_cli import run_training


def _outcome(subsystem: str, mae: float = 100.0, baseline: float = 200.0) -> TrainOutcome:
    return TrainOutcome(
        subsystem=subsystem,
        version=1,
        mae=mae,
        baseline_mae=baseline,
        mape=0.01,
        artifact_path=f"models/{subsystem}/v0001.joblib",
    )


async def test_trains_all_subsystems_and_reports_success() -> None:
    with patch(
        "insightpipe.ml.train_cli.train_subsystem",
        new=AsyncMock(side_effect=[_outcome(s) for s in ("N", "NE", "S", "SE")]),
    ) as mock:
        exit_code = await run_training(AsyncMock(), ["N", "NE", "S", "SE"])

    assert exit_code == 0
    assert mock.await_count == 4


async def test_nonzero_exit_when_one_fails_but_others_continue() -> None:
    with patch(
        "insightpipe.ml.train_cli.train_subsystem",
        new=AsyncMock(
            side_effect=[_outcome("N"), NotEnoughDataError("NE"), _outcome("S"), _outcome("SE")]
        ),
    ) as mock:
        exit_code = await run_training(AsyncMock(), ["N", "NE", "S", "SE"])

    assert exit_code == 1
    assert mock.await_count == 4


async def test_nonzero_exit_when_model_loses_to_baseline() -> None:
    with patch(
        "insightpipe.ml.train_cli.train_subsystem",
        new=AsyncMock(return_value=_outcome("SE", mae=300.0, baseline=200.0)),
    ):
        exit_code = await run_training(AsyncMock(), ["SE"])

    assert exit_code == 1
