from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from types import SimpleNamespace

import pytest

from filingrag.phase_a.contracts import Amount, Calculation, Filing, Request, Selection
from filingrag.schemas import ChunkRecord, ScoredChunk


@pytest.fixture
def history(monkeypatch, tmp_path):
    from filingrag.phase_a import service
    rows = [Filing("0001326801", "META", f"a{i}", form, f"https://example.org/{i}", day, end,
                   2025, fp, "abc") for i, (day, end, fp, form) in enumerate([
        ("2025-10-30", "2025-09-30", "Q3", "10-Q"), ("2026-01-29", "2025-12-31", "FY", "10-K")])]
    monkeypatch.setattr(service, "verified_filings", lambda root: rows)
    monkeypatch.setattr(service, "open_retriever", lambda *a: object())

    def select(request, filings, retriever, **kwargs):
        ranked = []
        claims = []
        for f in filings:
            period, n = ("Q3-2025", "19.37") if f.fp == "Q3" else ("FY2025", "72.22")
            text = f"For {period}, capital expenditures were ${n} billion."
            chunk = ChunkRecord(f.accession, text, f.ticker, f.form, period, "MD&A", f.filed,
                                "file", accession=f.accession, stop=len(text), source_url=f.url,
                                digest=sha256(text.encode()).hexdigest())
            ranked.append(ScoredChunk(chunk, 1))
            claims.append(dict(kind="actual", chunk_id=f.accession, metric="capex", period=period,
                               value=n, unit="billion USD", quote=text))
        monkeypatch.setattr("filingrag.generation.verified._generate", lambda *a: (claims, {}))
        return Selection(filings, [] if len(filings) == 2 else ["META/FY2025:unavailable"], ranked, [])

    monkeypatch.setattr(service, "select_evidence", select)
    return tmp_path


def test_meta(history):
    from filingrag.phase_a.service import run
    req = Request("Meta Q3 and FY2025 reported capex", "2026-06-30", "grounded")
    r = run(history, req, online=True)
    assert [a.value for a in r.amounts] == [Decimal("19370000000"), Decimal("72220000000")]
    assert len({c["accession"] for c in r.citations}) == 2
    assert r.calculation is None or r.calculation.value is None
    early = run(history, replace(req, as_of="2025-12-31"), online=True)
    assert all(a.value != Decimal("72220000000") for a in early.amounts)
    assert early.selection.missing and early.mode == "partial"


def test_no_growth_on_missing(history, monkeypatch):
    from filingrag.phase_a import service
    monkeypatch.setattr(service, "calculate", lambda *a: Calculation("missing", [], None, "", "", ["missing"]))
    r = service.run(history, Request("Compare META net income FY2024 and FY2025","2025-12-31","grounded"))
    assert r.calculation is None or r.calculation.value is None
    assert r.reasons and r.mode in {"partial", "abstain"}


def test_display_facts(history, monkeypatch):
    from filingrag.phase_a import service
    a = Amount("net_income", "a1", Decimal("12345"), "USD", "fact:1")
    monkeypatch.setattr(service, "calculate", lambda *args: Calculation("ok", [a], a.value, "USD", "values", []))
    monkeypatch.setattr(service, "provenance", lambda *args: SimpleNamespace(
        accession="a1", concept="NetIncomeLoss", url="https://example.org/1",
        start="2025-01-01", end="2025-12-31", value=a.value, unit=a.unit, metric=a.metric))
    r = service.run(history, Request("META net income FY2025","2026-06-30","grounded"))
    assert r.mode == "facts" and "12,345" in r.answer
    assert r.citations[0]["source_id"] == "fact:1"
    with pytest.raises(ValueError):
        service.run(history, Request("test", "2027-01-01", "baseline"))


def test_fast_does_not_use_models(monkeypatch, tmp_path):
    from filingrag.phase_a import service
    from filingrag.indexing.store import write_chunks
    row = Filing("0001326801", "META", "A", "10-K", "https://example.org",
                 "2026-01-29", "2025-12-31", 2025, "FY", "abc")
    monkeypatch.setattr(service, "verified_filings", lambda root: [row])
    def reject(*a):
        pytest.fail("BGE loaded in lexical mode")
    monkeypatch.setattr(service, "open_retriever", reject)
    texts = ["Capital expenditures for FY2025 were $72.22 billion.", "stock", "unrelated"]
    write_chunks([ChunkRecord(str(i), t, "META", "10-K", "FY2025", "Finance", row.filed,
                              "x", accession="A", source_url=row.url, stop=len(t),
                              digest=sha256(t.encode()).hexdigest()) for i, t in enumerate(texts)],
                 tmp_path / "chunks.jsonl")
    r = service.run(tmp_path, Request("META FY2025 capex", "2026-06-30", "temporal"), lexical=True)
    assert r.selection.ranked[0].chunk.text == texts[0]
    assert r.mode == "excerpts"
    assert r.selection.events[0]["backend"] == "lexical"


def test_dated_report_above_repeated_ticker(tmp_path, monkeypatch):
    from filingrag.phase_a import service
    from filingrag.indexing.store import write_chunks
    row = Filing("0001326801", "META", "A", "10-K", "https://example.org",
                 "2026-01-29", "2025-12-31", 2025, "FY", "abc")
    monkeypatch.setattr(service, "verified_filings", lambda root: [row])
    actual = "Capital expenditures, including finance leases, were $42 million for the year ended December 31, 2025."
    texts = [actual, "META META META FY2025 reported the META name change."] + ["profits"] * 12
    write_chunks([ChunkRecord(str(i), t, "META", "10-K", "FY2025", "Finance", row.filed,
                              "x", accession="A", source_url=row.url, stop=len(t),
                              digest=sha256(t.encode()).hexdigest()) for i, t in enumerate(texts)],
                 tmp_path / "chunks.jsonl")
    r = service.run(tmp_path, Request("Meta FY2025 reported capex", "2026-06-30", "temporal"), lexical=True)
    assert r.selection.ranked[0].chunk.text == actual


def test_capex_answer_needs_both_periods(history, monkeypatch):
    from filingrag.phase_a import service
    from filingrag.generation.verified import text_run

    def one_claim(*args, **kwargs):
        result = text_run(*args, **kwargs)
        result.amounts = result.amounts[:1]
        result.citations = result.citations[:1]
        result.answer = result.answer.splitlines()[0]
        return result

    monkeypatch.setattr(service, "text_run", one_claim)
    req = Request("Meta Q3 and FY2025 reported capex", "2026-06-30", "grounded")
    assert service.run(history, req, online=True).mode == "partial"


def test_statement_row_survives_repeated_prose(tmp_path, monkeypatch):
    from filingrag.phase_a import service
    from filingrag.indexing.store import write_chunks
    row = Filing("0001326801", "META", "A", "10-K", "https://example.org",
                 "2026-01-29", "2025-12-31", 2025, "FY", "abc")
    monkeypatch.setattr(service, "verified_filings", lambda root: [row])
    actual = "Statements of operations\nNet loss and comprehensive loss\n\n$\n\n(3,014)"
    texts = [actual] + ["Net income for the year ended December 31, 2025 was discussed."] * 15 + ["assets"] * 28
    write_chunks([ChunkRecord(str(i), t, "META", "10-K", "FY2025", "Finance", row.filed,
                              "x", accession="A", source_url=row.url, stop=len(t),
                              digest=sha256(t.encode()).hexdigest()) for i, t in enumerate(texts)],
                 tmp_path / "chunks.jsonl")
    r = service.run(tmp_path, Request("META FY2025 net income", "2026-06-30", "temporal"), lexical=True)
    assert r.selection.ranked[0].chunk.text == actual
    assert len(r.selection.ranked) == 10


@pytest.mark.parametrize("arm", ["baseline", "full", "temporal", "grounded"])
def test_earlier_inline_cutoff_applies_before_opening_index(history, monkeypatch, arm):
    import json
    from filingrag.phase_a import service

    cutoffs = []
    monkeypatch.setattr(service, "open_retriever", lambda root, day: cutoffs.append(day))
    req = Request("As of December 31, 2025, Meta Q3 and FY2025 reported capex", "2026-06-30", arm)
    r = service.run(history, req)
    assert cutoffs == ["2025-12-31"]
    assert [f.fp for f in r.selection.required] == ["Q3"]
    trace = json.loads(next((history / "traces").glob("*.json")).read_bytes())
    assert trace["original_request"]["question"] == req.question
    assert trace["request"]["question"] == "Meta Q3 and FY2025 reported capex"
    assert trace["request"]["as_of"] == "2025-12-31"


def test_controlled_online_does_not_call_grader(history, monkeypatch):
    from filingrag.phase_a import service
    select = service.select_evidence

    def no_retry(*args, **kwargs):
        assert kwargs["online"] is False
        return select(*args, **kwargs)

    monkeypatch.setattr(service, "select_evidence", no_retry)
    req = Request("Meta Q3 and FY2025 reported capex", "2026-06-30", "temporal")
    result = service.run(history, req, online=True, allow_retries=False)
    assert len(result.amounts) == 2


def test_lexical_control_uses_same_dates_without_period_filter(tmp_path, monkeypatch):
    from filingrag.phase_a import service
    from filingrag.indexing.store import write_chunks
    rows = [Filing("0001326801", "META", str(year), "10-K", "https://example.org",
                   f"{year+1}-01-29", f"{year}-12-31", year, "FY", "abc")
            for year in (2023, 2024, 2025)]
    monkeypatch.setattr(service, "verified_filings", lambda root: rows)
    texts = ["Statement of operations", "Net income\n1234", "Net income\n1235"]
    write_chunks([ChunkRecord(f.accession, t, "META", "10-K", f"FY{f.fy}", "Finance", f.filed,
                              "x", accession=f.accession, source_url=f.url, stop=len(t),
                              digest=sha256(t.encode()).hexdigest()) for f,t in zip(rows, texts)],
                 tmp_path / "chunks.jsonl")
    req = Request("META FY2023 net income", "2025-12-31", "full")
    result = service.run(tmp_path, req, lexical=True)
    assert "2024" in [h.chunk.accession for h in result.selection.ranked]
    assert "2025" not in [h.chunk.accession for h in result.selection.ranked]
    temporal = service.run(tmp_path, replace(req, arm="temporal"), lexical=True)
    assert all(h.chunk.accession == "2023" for h in temporal.selection.ranked)
