from collections import Counter

import pytest

from filingrag.eval.labels import resolve, validate


def test_splits(dev, held, approvals):
    for split, rows in [("dev", dev), ("held", held)]:
        ok = validate(rows, approvals(rows), split, final=True)
        assert Counter(r["kind"] for r in ok) == dict(single=10, comparison=10, narrative=5, impossible=5)
    with pytest.raises(ValueError):
        validate(held, approvals(held), "dev", final=True)
    assert validate(dev[:1], approvals(dev[:1]), "dev", final=False) == dev[:1]
    with pytest.raises(ValueError):
        validate(held[:1], approvals(held[:1]), "held", final=False)
    with pytest.raises(ValueError):
        validate(dev[:1], approvals(dev[:1]), "dev", final=True)


def test_revision(dev, approvals):
    ledger = approvals(dev)
    dev[0]["question"] += " revised"
    with pytest.raises(ValueError, match="review"):
        validate(dev, ledger, "dev", final=True)
    ledger[0]["decision"] = "reject"
    second = approvals(dev)[0]
    with pytest.raises(ValueError):
        validate(dev, ledger + [second], "dev", final=True)
    second["pass"] = 2
    assert validate(dev, ledger + [second], "dev", final=True)


@pytest.mark.parametrize("change", [
    {"reviewer": "draft"}, {"reviewer_type": "unknown"}, {"evidence_ids": []},
    {"decision": "reject"}, {"date": "yesterday"}, {"pass": 0}
])
def test_incomplete_reviews(pair, approvals, change):
    with pytest.raises(ValueError):
        validate([pair], [approvals([pair])[0] | change], "dev", final=False)


@pytest.mark.parametrize("section,key,bad", [
    ("scope", "ticker", "AMZN"), ("amounts", "value", 1.24),
    ("amounts", "scale", 0), ("amounts", "accession", "other")
])
def test_bad_operand(pair, approvals, section, key, bad):
    pair[section][0][key] = bad
    with pytest.raises(ValueError):
        validate([pair], approvals([pair]), "dev", final=False)


def test_missing_operand_group(pair, approvals):
    pair["groups"].pop()
    with pytest.raises(ValueError):
        validate([pair], approvals([pair]), "dev", final=False)


def test_span_alternatives(pair, history):
    assert resolve(pair, history) == [{"a", "b"}, {"c"}]


@pytest.mark.parametrize("field,value", [("sha256", "0"*64), ("stop", 100), ("accession", "other")])
def test_invalid_alternative_fails_even_if_another_matches(pair, history, field, value):
    pair["groups"][0][1][field] = value
    with pytest.raises(ValueError):
        resolve(pair, history)


def test_ineligible_and_unverified(pair, history):
    with pytest.raises(ValueError):
        resolve(pair | {"as_of": "2026-01-30"}, history)
    pair["scope"][0]["fy"] = 2022
    with pytest.raises(ValueError):
        resolve(pair, history)
    pair["scope"][0]["fy"] = 2025
    (history / "text/META-2025.txt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        resolve(pair, history)
