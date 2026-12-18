"""Synthetic model proposals must prove the requested actual before entering arithmetic."""

from decimal import Decimal

import pytest

from filingrag.generation import verified
from filingrag.phase_a.contracts import Filing, Request, Selection
from filingrag.phase_a.service import _combine
from filingrag.schemas import ChunkRecord, ScoredChunk


def proposal(quote, period="FY2025", metric="revenue"):
    quarter = period.startswith("Q")
    form = "10-Q" if quarter else "10-K"
    year = int(period[-4:])
    end = f"{year}-09-30" if quarter else f"{year}-12-31"
    filed = f"{year}-10-31" if quarter else f"{year + 1}-01-31"
    url = f"https://example.org/{period}"
    filing = Filing("0000000011", "META", period, form, url, filed, end, year,
                    "Q3" if quarter else "FY", "abc")
    chunk = ChunkRecord(period, quote, filing.ticker, form, period, "Financials", filed,
                        "file", accession=period, stop=len(quote), source_url=url)
    claim = dict(kind="actual", metric=metric, unit="billion USD", value="5", period=period,
                 quote=quote, chunk_id=period)
    return filing, ScoredChunk(chunk, 1), claim


def respond(monkeypatch, question, *proposals):
    filings, hits, claims = zip(*proposals)
    selection = Selection(list(filings), [], list(hits), [])
    monkeypatch.setattr(verified, "_generate", lambda *_: (list(claims), {}))
    request = Request(question, "2026-06-30", "temporal")
    result = verified.text_run(request, selection, online=True)
    _combine(None, request, {f.accession: f for f in filings}, result)
    return result


@pytest.mark.parametrize("quote", [
    "FY2025 advertising revenue was $5 billion.",
    "For FY2025, revenue from subscriptions totaled $5 billion.",
    "For the fourth quarter of FY2025, revenue was $5 billion.",
    "For the first six months of FY2025, revenue was $5 billion.",
    "Q4 FY2025 revenue was $5 billion.",
    "FY2025 revenue could reach $5 billion.",
    "FY2025 revenue may be $5 billion.",
    "Our FY2025 revenue target is $5 billion.",
    "Revenue for FY2025 was projected to be $5 billion.",
])
def test_total_requires_full_year_reported_amount(monkeypatch, quote):
    result = respond(monkeypatch, "Meta total revenue FY2025", proposal(quote))
    assert (result.mode, result.answer, result.calculation) == ("abstain", None, None)
    assert not result.amounts and not result.citations


@pytest.mark.parametrize("question", [
    "META adjusted revenue FY2025",
    "META advertising revenue FY2025",
    "What was META revenue guidance for FY2025?",
    "META forecast revenue FY2025",
    "META FY2025 operating income",
])
def test_unqualified_actual_cannot_answer_different_measure(monkeypatch, question):
    result = respond(monkeypatch, question, proposal("FY2025 revenue was $5 billion."))
    assert result.mode == "abstain"
    assert not result.amounts and not result.citations


@pytest.mark.parametrize("period,quote", [
    ("FY2025", "FY2025 consolidated net revenues totaled $5 billion."),
    ("FY2025", "In FY2025, we generated total revenue of $5 billion."),
    ("FY2025", "For the year ended December 31, 2025, revenue was $5 billion."),
    ("Q3-2025", "For the three months ended September 30, 2025, revenue was $5 billion."),
    ("Q3-2025", "Q3-2025 revenue was $5 billion."),
])
def test_supported_actuals_survive(monkeypatch, period, quote):
    question = "META revenue Q3 FY2025" if period.startswith("Q") else "META FY2025 revenue"
    result = respond(monkeypatch, question, proposal(quote, period))
    assert result.mode == "generated"
    assert result.amounts[0].value == Decimal("5E+9")
    assert result.citations[0]["quote"] == quote


@pytest.mark.parametrize("quote", [
    "Year-to-date revenue in Q3-2025 was $5 billion.",
    "For the nine months ended September 30, 2025, revenue was $5 billion.",
    "Q3-2025 annual revenue was $5 billion.",
])
def test_quarter_excludes_other_durations(monkeypatch, quote):
    result = respond(monkeypatch, "META Q3 FY2025 revenue", proposal(quote, "Q3-2025"))
    assert result.mode == "abstain"
    assert not result.amounts


def test_invalid_operand_is_not_used_for_comparison(monkeypatch):
    result = respond(monkeypatch, "Compare META revenue FY2024 and FY2025",
                     proposal("FY2024 revenue was $5 billion.", "FY2024"),
                     proposal("FY2025 advertising revenue was $5 billion."))
    assert result.mode == "partial"
    assert [a.accession for a in result.amounts] == ["FY2024"]
    assert result.calculation is None


def test_valid_issuer_alias_and_cash_purchases(monkeypatch):
    result = respond(monkeypatch, "Meta Platforms FY2025 cash purchases of PP&E",
                     proposal("For FY2025, cash purchases of property and equipment were $5 billion.",
                              metric="cash_ppe"))
    assert result.mode == "generated"
    assert result.amounts[0].metric == "cash_ppe"


def test_lease_inclusive_request_requires_lease_scope(monkeypatch):
    question = "META FY2025 capex including finance lease principal"
    general = proposal("FY2025 capital expenditures were $5 billion.", metric="capex")
    scoped = proposal("FY2025 capital expenditures, including principal payments on finance leases, "
                      "were $5 billion.", metric="capex")
    assert respond(monkeypatch, question, general).mode == "abstain"
    assert respond(monkeypatch, question, scoped).mode == "generated"


def test_cannot_relabel_a_quarter_as_full_year(monkeypatch):
    filing, hit, claim = proposal("FY2025 revenue was $5 billion.")
    quarter, _, _ = proposal("", "Q3-2025")
    hit.chunk.accession = quarter.accession
    hit.chunk.doc_type = quarter.form
    result = respond(monkeypatch, "META Q3 FY2025 revenue", (quarter, hit, claim))
    assert result.mode == "abstain"
    assert not result.amounts


@pytest.mark.parametrize("marker", [">", "<", "~", "\u2248", "\u2265", "\u2264", "\u00b1"])
def test_bounds_are_not_exact_amounts(marker, monkeypatch):
    r = respond(monkeypatch, "Meta total revenue FY2025",
                proposal(f"FY2025 revenue was {marker}$5 billion."))
    assert r.mode == "abstain" and not r.amounts


@pytest.mark.parametrize("arm", ["full", "baseline"])
def test_unresolved_quarter_cannot_use_annual_amount(arm, monkeypatch):
    _, hit, claim = proposal("FY2025 revenue was $5 billion.")
    selection = Selection([], ["META/2025-12-31:unavailable"], [hit], [])
    monkeypatch.setattr(verified, "_generate", lambda *_: ([claim], {}))
    request = Request("Meta quarterly revenue for 2025-12-31", "2026-06-30", arm)
    result = verified.text_run(request, selection, online=True)
    assert result.mode == "abstain" and not result.amounts
