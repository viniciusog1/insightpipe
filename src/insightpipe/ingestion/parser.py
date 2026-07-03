"""Parse ONS "Curva de Carga Horária" CSV content into validated records.

Format (semicolon-separated, dot decimal, naive Brasília timestamps):
    id_subsistema;nom_subsistema;din_instante;val_cargaenergiahomwmed
"""

import csv
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

EXPECTED_HEADER = ["id_subsistema", "nom_subsistema", "din_instante", "val_cargaenergiahomwmed"]
BRASILIA = ZoneInfo("America/Sao_Paulo")


class ParseError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class LoadRecord:
    subsystem: str
    measured_at: datetime  # UTC
    load_mwmed: Decimal


@dataclass(frozen=True, slots=True)
class ParseResult:
    records: list[LoadRecord]
    skipped: int


def parse_curva_carga(lines: Iterable[str]) -> ParseResult:
    reader = csv.reader(lines, delimiter=";")

    header = next(reader, None)
    if header != EXPECTED_HEADER:
        raise ParseError(f"unexpected CSV header: {header!r}")

    records: list[LoadRecord] = []
    skipped = 0
    for row in reader:
        record = _parse_row(row)
        if record is None:
            skipped += 1
        else:
            records.append(record)

    return ParseResult(records=records, skipped=skipped)


def _parse_row(row: list[str]) -> LoadRecord | None:
    if len(row) != 4:
        logger.warning("skipping row with %d columns: %r", len(row), row)
        return None

    subsystem, _name, instant_raw, load_raw = row
    try:
        naive = datetime.strptime(instant_raw, "%Y-%m-%d %H:%M:%S")  # noqa: DTZ007
        measured_at = naive.replace(tzinfo=BRASILIA).astimezone(UTC)
        load = Decimal(load_raw)
    except (ValueError, InvalidOperation):
        logger.warning("skipping unparseable row: %r", row)
        return None

    return LoadRecord(subsystem=subsystem, measured_at=measured_at, load_mwmed=load)
