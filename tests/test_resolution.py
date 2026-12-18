from dataclasses import replace

import pytest

from filingrag.agents.resolution import effective_request, resolve
from filingrag.phase_a.contracts import Filing, Request

Q = Filing("0001326801", "META", "Q", "10-Q", "https://example.org/Q", "2025-10-30",
           "2025-09-30", 2025, "Q3", "a" * 64)
Y = Filing("0001326801", "META", "Y", "10-K", "https://example.org/Y", "2026-01-30",
           "2025-12-31", 2025, "FY", "b" * 64)
N = Filing("0001045810", "NVDA", "N", "10-Q", "https://example.org/N", "2026-05-20",
           "2026-04-26", 2027, "Q1", "c" * 64)


def r(q, rows, day="2026-06-30", oracle=None):
    return resolve(Request(q, day, "temporal"), rows, oracle=oracle)


def test_focus_cutoff_and_latest():
    assert r("NVIDIA quarter ended 2026-04-26", [N]).slots[0].filing == N
    assert r("NVDA Q1 FY2027", [N]).slots[0].filing == N
    assert r("Meta latest 10-Q", [Q, Y]).slots[0].filing == Q
    assert r("Meta latest", [Q, Y], Q.filed).slots[0].filing == Q
    assert r("Meta latest", [Q, Y], Y.filed).slots[0].filing == Y
    assert r("Meta FY2025", [Y], "2025-12-31").missing == ["META/FY2025:unavailable"]
    assert r("Meta FY2025", [replace(Y, fy=None)]).missing
    assert r("Meta FY2025", [replace(Y, form="10-K/A")]).missing
    assert r("Meta FY2025", [Y, replace(Y, accession="Z")]).missing
    assert r("Meta FY2025 ended 2025-09-30", [Q, Y]).missing


def test_unknown_or_contradictory_latest_cannot_hide_behind_previous_period():
    for bad in (replace(Y, fy=None), replace(Y, fp=None), replace(Y, fp="Q3"),
                replace(Y, end=""), replace(Y, end="2026-02-01")):
        route = r("Meta latest", [bad, Q])
        assert route.slots[0].filing is None and route.missing
    late = replace(Q, filed="2026-03-31")
    assert r("Meta latest", [late, Y]).slots[0].filing == Y
    assert r("Meta quarter ended 2025-12-31", [Y]).missing
    assert r("Meta year ended 2025-12-31", [replace(Y, fy=None)]).missing


def test_strict_filing_window():
    start = replace(Y, accession="A", filed="2021-07-01", end="2021-05-31", fy=2021)
    stop = replace(Y, accession="B", filed="2026-06-30")
    rows = [start, stop, replace(start, filed="2021-06-30"), replace(stop, filed="2026-07-01"),
            replace(Q, form="10-Q/A"), replace(Q, filed="2025-09-31"), replace(Q, accession="")]
    assert r("META risks", rows, "2027-01-01").eligible == [start, stop]
    assert r("META risks", rows, "2021-06-30").eligible == []


@pytest.mark.parametrize("day", ["2026-6-30", "20260630", "2026-02-29", "2026-W08-1", "", None])
def test_strict_cutoff(day):
    with pytest.raises(ValueError, match="as_of"):
        r("META risks", [Q], day)


def test_period_keys_and_unresolved_slots():
    route = r("Meta Q3 and FY2025", [Q])
    assert [(s.period, s.filing) for s in route.slots] == [("Q3-FY2025", Q), ("FY2025", None)]
    assert route.missing == ["META/FY2025:unavailable"]
    assert r("Meta risks", [Q]).slots[0].period == "any"
    assert r("NVDA ended 2026-04-26", [N]).slots[0].period == "2026-04-26"
    failure = r("NVDA Q1 2026", [N])
    assert failure.slots == [] and failure.missing[0].startswith("request:clarify")


def test_diagnostic_eligibility():
    assert r("unclear", [Q, Y], oracle=["Q"]).slots[0].filing == Q
    assert r("unclear", [Q, Y], "2025-12-31", ["Y"]).missing
    assert r("Meta FY2025", [Y], oracle=[]).missing
    assert [s.filing for s in r("unclear", [Q, N, Y], oracle=["Y", "N", "Q"]).slots] == [Y, N, Q]
    for third in (replace(Y, ticker="AVGO", accession="A"), replace(Y, accession="A", fy=2024)):
        rows = [Q, N if third.ticker == "AVGO" else Y, third]
        assert r("unclear", rows, oracle=[f.accession for f in rows]).missing
    for bad in (replace(Y, fy=None), replace(Y, form="10-K/A")):
        assert not r("unclear", [Q, bad], oracle=["Q", "Y"]).slots


@pytest.mark.parametrize("prefix", [
    "As of October 1, 2025", "as of Oct. 1st 2025", "AS OF 1 October 2025",
    "Using filings through October 1 2025", "Filings available on 2025-10-01",
    "Using only SEC filings available as of 2025-10-01",
    "Based on filings filed on or before October 1, 2025",
    "Using filings available by Oct 1, 2025", "Filed by 2025-10-01",
])
def test_explicit_cutoff_is_not_a_fiscal_period(prefix):
    question = "what actual revenue did Meta report for Q3 FY2025?"
    original = Request(f"{prefix}, {question}", "2026-06-30", "temporal")
    effective = effective_request(original)
    assert effective == Request(question, "2025-10-01", "temporal")
    assert effective_request(effective) == effective
    assert original.question.startswith(prefix) and original.as_of == "2026-06-30"
    route = resolve(original, [Q, Y])
    assert route.eligible == [] and route.missing == ["META/Q3-FY2025:unavailable"]


def test_inline_cutoff_only_narrows_and_preserves_exact_period_end():
    query = "Meta quarter ended 2025-09-30 as of October 30, 2025?"
    original = Request(query, "2026-06-30", "grounded")
    assert effective_request(original) == Request(
        "Meta quarter ended 2025-09-30?", "2025-10-30", "grounded"
    )
    assert resolve(original, [Q, Y]).slots[0].filing == Q
    assert not r(query, [Q, Y], "2025-10-29").eligible
    assert r(query, [Q, Y], oracle=["Y"]).missing
    two = Request("As of 2026-01-01, Meta latest using filings through 2025-10-01",
                  "2026-06-30", "full")
    assert effective_request(two) == Request("Meta latest", "2025-10-01", "full")
    assert effective_request(original) == effective_request(effective_request(original))


@pytest.mark.parametrize("phrase", [
    "as of 2025-02-29", "as of October 32, 2025", "as of 2025-10-1",
    "as of 2025-10-01T12:00", "using filings through Septober 1, 2025",
    "filings available on October 2025", "as of", "as of 20251001", "as of Oct 1th, 2025",
])
def test_invalid_question_cutoff_cannot_fall_back_to_snapshot_date(phrase):
    with pytest.raises(ValueError, match="as_of"):
        r(f"Meta latest {phrase}", [Q, Y])


def test_mid_question_cutoff_preserves_period_and_punctuation():
    original = Request("Meta, as of Oct 31st, 2025, reported what for Q3 FY2025?", "2026-06-30", "full")
    assert effective_request(original) == Request(
        "Meta reported what for Q3 FY2025?", "2025-10-31", "full"
    )


def test_duration_limits_latest_and_date_queries_to_correct_forms():
    newest = replace(Q, accession="X", fy=2026, fp="Q1", end="2026-03-31", filed="2026-04-28")
    rows = [Q, Y, newest]
    assert r("Meta latest reported annual revenue", rows).slots[0].filing == Y
    assert r("Meta yearly revenue, most recent", rows).slots[0].filing == Y
    assert r("Meta latest reported quarterly revenue", [Q, Y]).slots[0].filing == Q
    assert r("Meta quarterly revenue for 2025-12-31", rows).missing
    assert r("Meta annual revenue for 2025-09-30", rows).missing
    assert r("Meta quarterly revenue for 2025-09-30", rows).slots[0].filing == Q


@pytest.mark.parametrize("question", [
    "Meta annual net income Q1 FY2026", "Meta Q3 FY2025 annual revenue",
    "Meta annual revenue from 10-Q", "Meta quarterly revenue 10-K",
    "Meta quarterly Q3 FY2025 and quarterly FY2025",
])
def test_conflicting_duration_is_a_request_error(question):
    route = r(question, [Q, Y])
    assert not route.slots and route.missing[0].startswith("request:conflict")


@pytest.mark.parametrize("question", [
    "Meta quarterly Q3 and annual FY2025 reported capex",
    "Meta quarterly revenue for Q3 FY2025 vs annual revenue for FY2025",
    "Meta Q3 FY2025 and FY2025 annual revenue",
    "Meta Q3 and FY2025 reported capex",
])
def test_duration_constraints_follow_coordinated_clauses(question):
    route = r(question, [Q, Y])
    assert [s.filing for s in route.slots] == [Q, Y] and not route.missing


def test_inline_cutoff_removes_whole_modifier():
    from filingrag.agents.resolution import effective_request
    from filingrag.phase_a.contracts import Request
    req = Request("NVDA Q2 FY2025 revenue according to filings available on June 1, 2024?",
                  "2026-06-30", "grounded")
    assert effective_request(req) == Request("NVDA Q2 FY2025 revenue?", "2024-06-01", "grounded")
