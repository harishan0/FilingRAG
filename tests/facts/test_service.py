from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import pytest

from filingrag.facts.service import build_facts, calculate
from filingrag.facts.store import lookup
from filingrag.phase_a.contracts import Amount, Calculation, Filing, Request


def ask(root: Path, filings: list[Filing], question: str, text: Sequence[Amount] = (),
        cutoff: str = "2026-06-30") -> Calculation:
    build_facts(root, filings)
    return calculate(root, Request(question, cutoff, "grounded"), filings, list(text))


def test_demo(cache, a, b):
    r = ask(cache((a, 100), (b, 80)), [a, b], "Compare net income")
    assert (r.status, r.value, r.unit) == ("ok", D(20), "USD")
    assert [x.accession for x in r.operands] == [a.accession, b.accession]
    for root, cutoff in [(cache((a, 100)), b.filed), (cache((a, 100), (b, 80)), b.end)]:
        r = ask(root, [a, b], "Compare net income", cutoff=cutoff)
        assert (r.status, r.value, r.formula) == ("missing", None, "")
        assert [x.accession for x in r.operands] == [a.accession]
        assert r.reasons


def test_rounding(cache, a):
    t = Amount("net_income", a.accession, D("1.2E+2"), "USD", "span1")
    root = cache((a, 119))
    assert ask(root, [a], "Net income", [t]).value == D(119)
    r = ask(root, [a], "Net income", [replace(t, value=D(120))])
    assert (r.status, r.value) == ("conflict", None)
    assert "span1" in {x.source_id for x in r.operands}
    assert any(x.source_id.startswith("fact:") for x in r.operands)


def test_concepts(cache, a):
    rows = [(a, 45, dict(concept="Revenues")),
            (a, 46, dict(concept="RevenueFromContractWithCustomerExcludingAssessedTax")),
            (a, 20, dict(concept="PaymentsToAcquirePropertyPlantAndEquipment"))]
    root = cache(*rows)
    r = ask(root, [a], "Revenue")
    assert (r.status, r.value) == ("conflict", None)
    assert {x.value for x in r.operands} == {D(45), D(46)}
    assert ask(root, [a], "Cash purchases of PP&E").value == D(20)
    assert ask(root, [a], "META capex").status == "unsupported"


def test_scope_and_missing_text(cache, a, b):
    x = replace(a, cik="0000000098", ticker="X", accession="0000000098-24-000001")
    y = replace(b, cik=x.cik, ticker=x.ticker, accession="0000000098-25-000001")
    root = cache((a, 10), (b, 12), (x, 13), (y, 9))
    r = ask(root, [a, b, x, y], "Show net income")
    assert (r.status, r.value, r.formula) == ("ok", None, "values")
    assert [v.value for v in r.operands] == [D(10), D(12), D(13), D(9)]
    t = Amount("net_income", b.accession, D(13), "USD", "span2")
    r = ask(cache((a, 10)), [a, b], "Compare net income", [t])
    assert (r.status, r.value) == ("missing", None)


def test_unsupported_and_empty(tmp_path):
    result = calculate(tmp_path, Request("Net income", "2025-01-01", "temporal"), [], [])
    assert (result.status, result.formula, result.value) == ("unsupported", "", None)
    assert result.reasons
    result = ask(tmp_path, [], "Show net income")
    assert result.status == "missing"
    assert result.reasons


def test_cutoff_and_conflict_precedence(cache, a, b):
    root = cache((a, 100), (b, 80), (b, 85))
    future = Amount("net_income", b.accession, D(85), "USD", "future-statement")
    result = ask(root, [a, b], "Compare net income", [future], b.end)
    assert (result.status, result.formula, result.value) == ("missing", "", None)
    assert len(result.reasons) == 1
    assert b.accession not in repr(result)
    assert future.source_id not in repr(result)
    result = ask(cache((b, 80), (b, 85)), [a, b], "Compare net income")
    assert (result.status, result.value, result.formula) == ("conflict", None, "")
    assert {x.value for x in result.operands} == {D(80), D(85)}
    assert result.reasons


def test_equal_concepts_choose_lowest_id(cache, a):
    root = cache((a, 45, dict(concept="Revenues")),
                 (a, 45, dict(concept="RevenueFromContractWithCustomerExcludingAssessedTax")))
    result = ask(root, [a], "Revenue")
    rows = lookup(root, a, "revenue", a.filed)
    assert len(rows) == 2
    assert [v.source_id for v in result.operands] == [min(x.source_id for x in rows)]


def test_incompatible_starts_and_units(cache, a):
    root = cache((a, 42), (a, 42, dict(start="2023-01-29")))
    result = ask(root, [a], "Net income")
    assert (result.status, result.value, result.formula) == ("incompatible", None, "")
    assert len(result.operands) == 2
    assert result.reasons
    t = Amount("net_income", a.accession, D(42), "EUR", "other-unit")
    assert ask(cache((a, 42)), [a], "Net income", [t]).status == "incompatible"


@pytest.mark.parametrize("amount,rounded", [(125, "1.3E+2"), (-125, "-1.3E+2")])
def test_half_up_and_matching_scope(cache, a, b, amount, rounded):
    text = Amount("net_income", a.accession, D(rounded), "USD", "rounded")
    unrelated = [replace(text, metric="revenue", value=D(5)), replace(text, accession=b.accession)]
    result = ask(cache((a, amount)), [a], "Net income", [text, *unrelated])
    assert result.value == D(amount)


def test_statement_disagreement_before_missing(cache, a):
    root = cache((a, 42, dict(concept="Revenues")))
    exact = Amount("net_income", a.accession, D(115), "USD", "exact")
    coarse = replace(exact, value=D("1.2E+2"), source_id="coarse")
    assert ask(root, [a], "Net income", [exact, coarse]).status == "missing"
    result = ask(root, [a], "Net income", [replace(exact, value=D(114)), coarse])
    assert result.status == "conflict"
    assert {x.source_id for x in result.operands} == {"exact", "coarse"}
