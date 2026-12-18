from dataclasses import replace
from decimal import Decimal as D

import pytest

from filingrag.facts.arithmetic import compute, intent
from filingrag.phase_a.contracts import Amount, Filing


def amt(f: Filing, v: int) -> Amount:
    return Amount("net_income", f.accession, D(v), "USD", f"fact:{f.accession}")


def test_intent():
    assert intent("Compare net income") == ("net_income", "difference")
    assert intent("Revenue growth") == ("revenue", "percent")
    assert intent("Cash purchases of PP&E") == ("cash_ppe", "values")
    for question in ("META capex including finance lease principal",
                     "Revenue guidance", "Adjusted net income", "Why did revenue fall?",
                     "Net income margin", "Revenue and net income"):
        assert intent(question) is None


def test_chronology(a, b):
    left, right = amt(a, 100), amt(b, 80)
    result = compute("percent", [b, a], [right, left])
    assert (result.operands, result.value, result.unit) == ([left, right], D(-20), "%")
    assert result.formula == "(80 - 100) / 100 * 100"
    diff = compute("difference", [a, b], [left, right])
    assert (diff.value, diff.unit, diff.formula) == (D(20), "USD", "abs(80 - 100)")


@pytest.mark.parametrize("base", [-1, 0])
def test_invalid_growth(a, b, q, base):
    for first, last, n in ((a, b, base), (q, b, 10), (a, replace(b, cik="0000000000"), 10)):
        r = compute("percent", [first, last], [amt(first, n), amt(last, 80)])
        assert (r.status, r.value) == ("incompatible", None)
        assert r.reasons


@pytest.mark.parametrize("question,expected", [
    ("META actual REVENUES for FY2024", ("revenue", "values")),
    ("What was the percentage change in net income?", ("net_income", "percent")),
    ("FY2024 to FY2025 % change in revenue", ("revenue", "percent")),
    ("Absolute difference in cash purchases of property, plant and equipment",
     ("cash_ppe", "difference")),
    ("Show cash purchases of property, plant, and equipment", ("cash_ppe", "values")),
    ("Compare revenue growth", None),
    ("Forecasted net income", None),
    ("Tell me about revenue drivers", None),
    ("Net income attributable to common shareholders", None),
    ("Revenue per share", None),
    ("Net income and operating expenses", None),
    ("Cloud revenue", None),
    ("Non-GAAP net income", None),
    ("Explain revenue growth", None),
    ("Did revenue increase?", None),
    ("Net incomes", None),
    ("Unrevenue", None),
])
def test_phrase_boundaries(question, expected):
    assert intent(question) == expected


@pytest.mark.parametrize("modifier", ["YoY", "year-over-year", "year over year"])
def test_unverified_yoy_is_not_ordinary_growth(modifier):
    periods = "META Q1 FY2025 and Q2 FY2025"
    assert intent(f"{periods} {modifier} revenue growth") is None
    assert intent(f"{periods} revenue growth") == ("revenue", "percent")


@pytest.mark.parametrize("question,metric", [
    ("META 10-Q for Q3 FY2025 revenue", "revenue"),
    ("NVIDIA Q3-FY2026 net income", "net_income"),
    ("NVIDIA first quarter of FY2027 revenue", "revenue"),
    ("AMZN 10-K FY2024 net income", "net_income"),
    ("Show META second fiscal quarter of FY2025 revenue", "revenue"),
    ("NVIDIA third-quarter FY2025 net income", "net_income"),
])
def test_filing_and_period_phrases(question, metric):
    assert intent(question) == (metric, "values")


@pytest.mark.parametrize("question,expected", [
    ("Total net revenues across all businesses in fiscal year 2022?", ("revenue", "values")),
    ("Consolidated quarterly income statement revenue, Q3 FY2023 alone", ("revenue", "values")),
    ("What cash did AMZN spend on purchases of property and equipment?", ("cash_ppe", "values")),
    ("Cash purchases of property and equipment, FY2022", ("cash_ppe", "values")),
    ("Net income or loss, with a loss as a negative figure.", ("net_income", "values")),
    ("What did MU earn in net income for Q2, excluding the first quarter?", ("net_income", "values")),
    ("Q3 FY2022 net income excluding earlier quarters", ("net_income", "values")),
    ("Net revenue dollar difference between the years", ("revenue", "difference")),
    ("Please include both figures and the dollar gap for net income.", ("net_income", "difference")),
    ("How far apart were the two annual revenue figures?", ("revenue", "difference")),
    ("State each year’s revenue and its absolute change.", ("revenue", "difference")),
    ("Show the net income growth in percent", ("net_income", "percent")),
    ("Final revenue as of May 6, 2024", ("revenue", "values")),
    ("Net income using filings through April 11, 2023", ("net_income", "values")),
    ("Actual revenue according to filings available on July 10, 2023", ("revenue", "values")),
    ("Cash purchases of equipment and inventory", None),
    ("Revenue excluding hardware sales", None),
    ("Net income excluding taxes", None),
    ("Net income and cash purchases of property and equipment", None),
    ("Projected annual net revenues", None),
    ("Revenue dollar gap and percentage change", None),
    ("Revenue growth in dollars", None),
    ("Net revenue YoY growth", None),
    ("Cumulative net income for the first three quarters", None),
])
def test_financial_phrases(question, expected):
    assert intent(question) == expected


def test_direct_values_preserve_request_order(a, b, q):
    operands = [amt(b, 80), amt(a, 10)]
    result = compute("values", [b, a], operands)
    assert (result.status, result.unit, result.value) == ("ok", "USD", None)
    assert result.operands == operands
    assert compute("values", [a], [amt(a, 10)]).value == D(10)
    assert compute("values", [b, a, q], operands + [amt(q, 7)]).status == "incompatible"


def test_quarter_comparison(q):
    earlier = replace(q, end="2024-07-28", fp="Q2", accession="0000000099-24-000003")
    result = compute("percent", [earlier, q], [amt(earlier, 80), amt(q, 100)])
    assert (result.status, result.value) == ("ok", D(25))


def test_incompatible_operands(a, b):
    left, right = amt(a, 20), amt(b, 40)
    for filings, values in [
        ([a, a], [left, left]),
        ([a, b], [left, replace(right, unit="EUR")]),
        ([a, b], [left, replace(right, metric="revenue")]),
        ([a, b], [left, left]),
        ([a, b], [left]),
    ]:
        result = compute("difference", filings, values)
        assert (result.status, result.value, result.formula) == ("incompatible", None, "")
        assert result.operands == values
        assert result.reasons
