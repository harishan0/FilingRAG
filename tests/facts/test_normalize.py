import json
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from filingrag.facts.normalize import normalize


def test_range(cache, a, b, q):
    root = cache((a, 100), (b, 90), (q, 20),
        (b, 888, dict(start="2023-01-30", end=a.end)),
        (q, 60, dict(start="2024-01-29")), (q, 40, dict(start="2024-05-06")))
    assert {r.accession: r.value for r in normalize(root, [a, b, q])} == {
        a.accession: D(100), b.accession: D(90), q.accession: D(20)}
    assert len(normalize(root, [a, b, q])) == 3
    assert normalize(cache((b, 888, dict(start="2023-01-30", end=a.end))), [a, b]) == []


@pytest.mark.parametrize("bad", [dict(unit="EUR"), dict(taxonomy="dei"),
    dict(form="10-K/A"), dict(accn="other"), dict(segment="x"),
    dict(concept="OperatingIncomeLoss"), dict(filed="2025-01-01")])
def test_scope(cache, a, bad):
    assert normalize(cache((a, 1, bad)), [a]) == []


def test_unknown_focus(cache, q):
    assert normalize(cache((q, 42)), [replace(q, fp=None)]) == []


@pytest.mark.parametrize("days", [88, 89, 90, 91, 92, 93, 97, 98, 99])
def test_quarter_boundaries(cache, q, days):
    start = date.fromisoformat(q.end) - timedelta(days=days - 1)
    root = cache((q, 42, dict(start=start.isoformat(), fy=2023, fp="FY")))
    assert bool(normalize(root, [q])) == (days in {89, 90, 91, 92, 98})


def test_original_focus_and_window(cache, a):
    for changed in (replace(a, fy=None), replace(a, fp="Q4"), replace(a, form="10-K/A"),
                    replace(a, filed="2026-07-01"), replace(a, filed="2021-06-30")):
        assert normalize(cache((changed, 42)), [changed]) == []


def test_bad_payload(cache, a):
    root = cache((a, 100))
    path = root / "companyfacts" / f"{a.cik}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cik"] = 98
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        normalize(root, [a])
    with pytest.raises(ValueError):
        normalize(cache((a, float("inf"))), [a])


def test_canonical_decimal_and_distinct_observations(cache, a):
    root = cache((a, 100), (a, 100.0), (a, 100.15))
    facts = normalize(root, [a])
    assert [r.source_id for r in facts] == sorted({r.source_id for r in facts})
    assert len(facts) == 2
    assert {r.value for r in facts} == {D("100"), D("100.15")}
