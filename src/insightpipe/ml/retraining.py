"""Weekly retraining with an automatic promotion gate.

Note (spec): candidate.test_mae and active.test_mae come from different test
windows — deliberate approximation; real degradation is tracked by the daily
evaluation job.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.core.config import get_settings
from insightpipe.core.db import session_scope
from insightpipe.ml.train import TEST_WEEKS_DEFAULT, train_subsystem
from insightpipe.models import ModelVersion
from insightpipe.repositories.model_versions import ModelVersionRepository

logger = logging.getLogger(__name__)

SUBSYSTEMS = ("N", "NE", "S", "SE")


@dataclass(frozen=True)
class RetrainOutcome:
    subsystem: str
    version: int
    promoted: bool
    reason: str
    mae: float
    baseline_mae: float


async def _latest_active(
    session_factory: async_sessionmaker[AsyncSession], subsystem: str
) -> ModelVersion | None:
    async with session_factory() as session:
        return await ModelVersionRepository(session).latest_active(subsystem)


async def _promote(
    session_factory: async_sessionmaker[AsyncSession], subsystem: str, version: int
) -> None:
    async with session_scope(session_factory) as session:
        await ModelVersionRepository(session).promote(subsystem, version)


async def retrain_subsystem(
    session_factory: async_sessionmaker[AsyncSession],
    subsystem: str,
    *,
    models_dir: Path = Path("models"),
    test_weeks: int = TEST_WEEKS_DEFAULT,
    tolerance: float | None = None,
) -> RetrainOutcome:
    tolerance = get_settings().promotion_tolerance if tolerance is None else tolerance
    active = await _latest_active(session_factory, subsystem)
    outcome = await train_subsystem(
        session_factory, subsystem, models_dir=models_dir, test_weeks=test_weeks, activate=False
    )

    if not outcome.beats_baseline:
        reason = "loses to naive baseline"
    elif active is not None and outcome.mae > float(active.test_mae) * (1 + tolerance):
        reason = f"regression vs active v{active.version} beyond {tolerance:.0%}"
    else:
        await _promote(session_factory, subsystem, outcome.version)
        logger.info("%s v%d promoted (MAE %.1f)", subsystem, outcome.version, outcome.mae)
        return RetrainOutcome(
            subsystem=subsystem,
            version=outcome.version,
            promoted=True,
            reason="passed gate",
            mae=outcome.mae,
            baseline_mae=outcome.baseline_mae,
        )

    logger.warning("%s v%d NOT promoted: %s", subsystem, outcome.version, reason)
    return RetrainOutcome(
        subsystem=subsystem,
        version=outcome.version,
        promoted=False,
        reason=reason,
        mae=outcome.mae,
        baseline_mae=outcome.baseline_mae,
    )


async def retrain_all(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    subsystems: tuple[str, ...] = SUBSYSTEMS,
    models_dir: Path = Path("models"),
) -> list[RetrainOutcome]:
    results: list[RetrainOutcome] = []
    for subsystem in subsystems:
        try:
            results.append(
                await retrain_subsystem(session_factory, subsystem, models_dir=models_dir)
            )
        except Exception as exc:
            logger.exception("retraining failed for %s, continuing", subsystem)
            # failures must stay visible to callers (worker metrics/exit codes),
            # not just in logs — version=0 marks "no candidate produced"
            results.append(
                RetrainOutcome(
                    subsystem=subsystem,
                    version=0,
                    promoted=False,
                    reason=f"error: {exc!r}",
                    mae=float("nan"),
                    baseline_mae=float("nan"),
                )
            )
    return results
