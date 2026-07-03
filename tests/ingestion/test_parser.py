"""Parser: ONS curva-carga CSV lines -> validated records with UTC timestamps."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from insightpipe.ingestion.parser import ParseError, parse_curva_carga

FIXTURE = Path(__file__).parent.parent / "fixtures" / "curva_carga_sample.csv"


def _parse_fixture():  # type: ignore[no-untyped-def]
    with FIXTURE.open(encoding="utf-8") as f:
        return parse_curva_carga(f)


def test_parses_all_valid_rows() -> None:
    result = _parse_fixture()

    assert len(result.records) == 8
    assert result.skipped == 0


def test_converts_brasilia_time_to_utc() -> None:
    result = _parse_fixture()

    first = result.records[0]
    # 2026-01-01 00:00 America/Sao_Paulo (UTC-3) == 03:00 UTC
    assert first.measured_at == datetime(2026, 1, 1, 3, 0, tzinfo=UTC)


def test_extracts_subsystem_code_and_decimal_load() -> None:
    result = _parse_fixture()

    first = result.records[0]
    assert first.subsystem == "N"
    assert first.load_mwmed == Decimal("7622.60599999")
    codes = {r.subsystem for r in result.records}
    assert codes == {"N", "NE", "S", "SE"}


def test_skips_malformed_rows_and_counts_them() -> None:
    lines = [
        "id_subsistema;nom_subsistema;din_instante;val_cargaenergiahomwmed",
        "N;NORTE;2026-01-01 00:00:00;7622.606",
        "NE;NORDESTE;2026-01-01 00:00:00;",  # empty load
        "S;SUL;not-a-date;11137.516",  # bad timestamp
        "SE;SUDESTE/CENTRO-OESTE;2026-01-01 00:00:00;abc",  # bad number
        "X;ONLY;THREE",  # wrong column count
    ]

    result = parse_curva_carga(iter(lines))

    assert len(result.records) == 1
    assert result.skipped == 4


def test_rejects_unexpected_header() -> None:
    lines = ["foo;bar;baz;qux", "N;NORTE;2026-01-01 00:00:00;7622.606"]

    with pytest.raises(ParseError, match="header"):
        parse_curva_carga(iter(lines))
