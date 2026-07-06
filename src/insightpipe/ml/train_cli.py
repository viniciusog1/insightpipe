"""Train models: `python -m insightpipe.ml.train_cli --subsystem all`."""

import argparse
import asyncio
import logging
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from insightpipe.core.db import create_engine, create_session_factory
from insightpipe.ml.train import TEST_WEEKS_DEFAULT, train_subsystem

logger = logging.getLogger(__name__)

SUBSYSTEMS = ("N", "NE", "S", "SE")


async def run_training(
    session_factory: async_sessionmaker[AsyncSession],
    subsystems: list[str],
    *,
    models_dir: Path = Path("models"),
    test_weeks: int = TEST_WEEKS_DEFAULT,
) -> int:
    failed = False
    for subsystem in subsystems:
        try:
            outcome = await train_subsystem(
                session_factory, subsystem, models_dir=models_dir, test_weeks=test_weeks
            )
        except Exception:
            logger.exception("training failed for %s, continuing", subsystem)
            failed = True
            continue
        beats = "beats baseline" if outcome.beats_baseline else "LOSES TO BASELINE"
        print(
            f"{outcome.subsystem:>3} v{outcome.version}: "
            f"MAE={outcome.mae:.1f} vs naive={outcome.baseline_mae:.1f} "
            f"MAPE={outcome.mape * 100:.2f}% -> {beats}"
        )
        if not outcome.beats_baseline:
            failed = True
    return 1 if failed else 0


async def _main(subsystems: list[str], test_weeks: int) -> int:
    engine = create_engine()
    try:
        return await run_training(create_session_factory(engine), subsystems, test_weeks=test_weeks)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train 24h-ahead load forecasting models")
    parser.add_argument("--subsystem", default="all", choices=[*SUBSYSTEMS, "all"])
    parser.add_argument("--test-weeks", type=int, default=TEST_WEEKS_DEFAULT)
    args = parser.parse_args()

    chosen = list(SUBSYSTEMS) if args.subsystem == "all" else [args.subsystem]
    raise SystemExit(asyncio.run(_main(chosen, args.test_weeks)))
