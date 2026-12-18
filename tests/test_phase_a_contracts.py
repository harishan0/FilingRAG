import json
from decimal import Decimal
from pathlib import Path

from filingrag.schemas import ChunkRecord, RetrievalFilters

DATA = json.loads((Path(__file__).parent / "fixtures/phase_a/tiny.json").read_text())


def test_legacy_and_filters():
    legacy = DATA["legacy"]
    enriched = ChunkRecord(**legacy, accession="early", start=0, stop=6,
                           digest="abc", source_url="https://example.org/q")
    assert ChunkRecord.from_dict(legacy).accession == ""
    assert RetrievalFilters(accessions=[enriched.accession]).matches(enriched)
    assert not RetrievalFilters(accessions=["other"]).matches(enriched)
    assert ChunkRecord.from_dict(enriched.to_dict()) == enriched


def test_snapshot_types():
    from filingrag.phase_a.contracts import Amount, Filing
    filings = [Filing(*f) for f in DATA["filings"]]
    amount = Amount("net_income", filings[0].accession, Decimal("123.45"), "USD", "test")
    assert [(f.fp, f.end) for f in filings] == [("Q1", "2025-04-26"), ("FY", "2026-01-31")]
    assert amount.value == Decimal("123.45")
