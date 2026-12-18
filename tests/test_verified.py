import hashlib
from decimal import Decimal

from filingrag.phase_a.contracts import Request, Selection
from filingrag.schemas import ChunkRecord, ScoredChunk


def case():
    quote = "For FY2025, net income was $72.22 billion."
    text = quote + " We expect net income of $88 billion for FY2026."
    c = ChunkRecord("k", text, "ZZZ", "10-K", "FY2025", "Income", "2026-02-01",
                    "file", accession="a", start=5, stop=5+len(text),
                    source_url="https://example.org", digest=hashlib.sha256(text.encode()).hexdigest())
    actual = dict(chunk_id="k", quote=quote, period="FY2025", metric="net_income",
                  value="72.22", unit="billion USD", kind="actual")
    return Selection([], [], [ScoredChunk(c, 1)], []), actual


def test_actuals_only():
    from filingrag.generation.verified import validate_claim
    selection, actual = case()
    assert validate_claim(actual, selection)["quote"] == actual["quote"]
    for change in [dict(quote="invented"), dict(value="777"), dict(period="FY2024"),
                   dict(kind="forecast"), dict(chunk_id="other"), dict(unit="USD"),
                   dict(metric="revenue"), dict(value="88", quote="We expect net income of $88 billion for FY2026.")]:
        assert validate_claim({**actual, **change}, selection) is None
    assert validate_claim({}, selection) is None


def test_no_generator():
    from filingrag.generation.verified import text_run
    result = text_run(Request("ZZZ FY2025 net income", "2026-02-01", "full"), case()[0], online=False)
    assert (result.mode, result.answer, result.amounts) == ("excerpts", None, [])


def test_fixed_model(monkeypatch):
    from filingrag.generation import verified
    selection, actual = case()
    monkeypatch.setattr(verified, "_generate", lambda *a: ([actual], {"total_tokens": 10}))
    req = Request("ZZZ FY2025 net income", "2026-02-01", "full")
    result = verified.text_run(req, selection, online=True)
    assert result.amounts[0].value == Decimal("7.222E+10")
    assert result.amounts[0].value.as_tuple().exponent == 7
    assert result.citations[0]["start"] == 5
    assert result.usage["total_tokens"] == 10
    monkeypatch.setattr(verified, "_generate", lambda *a: ([{}], {}))
    assert verified.text_run(req, selection, online=True).mode == "abstain"


def test_bind_claim_to_full_sentence():
    from filingrag.generation.verified import validate_claim
    for text, quote, metric in [
        ("FY2025 net loss was $5 million.", "FY2025 net loss was $5 million.", "net_income"),
        ("FY2025 revenue was $5 billion.", "FY2025 revenue was $5", "revenue"),
        ("Adjusted FY2025 revenue was $5 billion.", "FY2025 revenue was $5 billion", "revenue"),
        ("FY2025 revenue rose from $5 billion in 2024.", "FY2025 revenue rose from $5 billion in 2024.", "revenue"),
        ("FY2025 revenue was $5 billion in guidance.", "FY2025 revenue was $5 billion", "revenue")
    ]:
        selection, actual = case()
        c = selection.ranked[0].chunk
        c.text, c.stop = text, c.start + len(text)
        claim = {**actual, "quote": quote, "metric": metric, "value": "5",
                 "unit": "million USD" if metric == "net_income" else "billion USD" if "billion" in quote else "USD"}
        assert validate_claim(claim, selection) is None


def test_wrong_measure(monkeypatch):
    from filingrag.generation import verified
    selection, actual = case()
    monkeypatch.setattr(verified, "_generate", lambda *a: ([actual], {}))
    req = Request("ZZZ FY2025 revenue", "2026-02-01", "full")
    assert verified.text_run(req, selection, online=True).mode == "abstain"


def test_no_truncated_decimal_or_prior_year():
    from filingrag.generation.verified import validate_claim
    from filingrag.phase_a.contracts import Filing
    selection, claim = case()
    selection.required.append(Filing("0000000001", "ZZZ", "a", "10-K", "https://example.org",
                                     "2026-02-01", "2025-12-31", 2025, "FY", "abc"))
    for text, quote, unit in [
        ("FY2025 revenue was $5.23 billion.", "FY2025 revenue was $5.", "USD"),
        ("For the year ended December 31, 2025 revenue rose from $5 million in 2024.", None, "million USD"),
    ]:
        c = selection.ranked[0].chunk
        c.text, c.stop = text, c.start + len(text)
        assert validate_claim({**claim, "metric":"revenue", "quote":quote or text,
                               "value":"5", "unit":unit}, selection) is None
