"""Promotion gate: promote when beating baseline and not regressing vs active."""

from unittest.mock import AsyncMock, MagicMock, patch

from insightpipe.ml.retraining import retrain_all, retrain_subsystem
from insightpipe.ml.train import TrainOutcome


def _outcome(mae: float, baseline: float, version: int = 2) -> TrainOutcome:
    return TrainOutcome(
        subsystem="SE",
        version=version,
        mae=mae,
        baseline_mae=baseline,
        mape=0.01,
        artifact_path=f"models/SE/v{version:04d}.joblib",
    )


def _active(test_mae: float) -> MagicMock:
    active = MagicMock()
    active.version = 1
    active.test_mae = test_mae
    return active


def _patched(train_outcome: TrainOutcome, active: MagicMock | None):  # type: ignore[no-untyped-def]
    return (
        patch(
            "insightpipe.ml.retraining.train_subsystem", new=AsyncMock(return_value=train_outcome)
        ),
        patch("insightpipe.ml.retraining._latest_active", new=AsyncMock(return_value=active)),
        patch("insightpipe.ml.retraining._promote", new=AsyncMock()),
    )


async def test_promotes_when_beats_baseline_and_no_regression() -> None:
    p1, p2, p3 = _patched(_outcome(mae=100.0, baseline=200.0), _active(test_mae=95.0))
    with p1, p2, p3 as promote_mock:
        result = await retrain_subsystem(AsyncMock(), "SE", tolerance=0.10)

    assert result.promoted is True
    promote_mock.assert_awaited_once()


async def test_holds_when_loses_to_baseline() -> None:
    p1, p2, p3 = _patched(_outcome(mae=250.0, baseline=200.0), _active(test_mae=95.0))
    with p1, p2, p3 as promote_mock:
        result = await retrain_subsystem(AsyncMock(), "SE", tolerance=0.10)

    assert result.promoted is False
    assert "baseline" in result.reason
    promote_mock.assert_not_awaited()


async def test_holds_when_regressing_beyond_tolerance() -> None:
    # active 95.0, tolerance 10% -> limit 104.5; candidate 110 must hold
    p1, p2, p3 = _patched(_outcome(mae=110.0, baseline=200.0), _active(test_mae=95.0))
    with p1, p2, p3 as promote_mock:
        result = await retrain_subsystem(AsyncMock(), "SE", tolerance=0.10)

    assert result.promoted is False
    assert "regression" in result.reason
    promote_mock.assert_not_awaited()


async def test_promotes_first_model_when_no_active() -> None:
    p1, p2, p3 = _patched(_outcome(mae=100.0, baseline=200.0, version=1), None)
    with p1, p2, p3 as promote_mock:
        result = await retrain_subsystem(AsyncMock(), "SE", tolerance=0.10)

    assert result.promoted is True
    promote_mock.assert_awaited_once()


async def test_retrain_all_continues_after_failure() -> None:
    with patch(
        "insightpipe.ml.retraining.retrain_subsystem",
        new=AsyncMock(side_effect=[RuntimeError("boom"), AsyncMock(promoted=True)]),
    ) as mock:
        results = await retrain_all(AsyncMock(), subsystems=("N", "SE"))

    assert mock.await_count == 2
    assert len(results) == 2  # failure stays visible as an outcome
    failed = results[0]
    assert failed.subsystem == "N"
    assert failed.promoted is False
    assert failed.version == 0
    assert failed.reason.startswith("error:")
