from dataclasses import replace
from decimal import Decimal

from filingrag.eval.metrics import covered, numeric
from filingrag.phase_a.contracts import Amount, Calculation, Run, Selection


def test_top_ten():
    groups = [{"a", "b"}, {"c"}]
    assert covered(groups, ["b", "c"])
    assert not covered(groups, ["a"] + list("defghijkl") + ["c"])
    assert not covered(groups, ["a", "b"])
    assert not covered([], ["a"])


NEW = Amount("net_income", "META-2025", Decimal(1235000), "USD", "a")
OLD = Amount("net_income", "META-2023", Decimal(1135000), "USD", "c")
ANSWER = Run(Selection([], [], [], []), "1.24 million", [NEW], None, [], "generated", [], {})


def test_exact(single):
    assert numeric(single, ANSWER, enabled=True) == 1
    for bad in [replace(NEW, accession=OLD.accession), replace(NEW, unit="EUR"),
                replace(NEW, metric="revenue"), replace(NEW, value=Decimal(1234999))]:
        assert numeric(single, replace(ANSWER, amounts=[bad]), enabled=True) == 0
    for mode in ["partial", "abstain", "error", "excerpts"]:
        assert numeric(single, replace(ANSWER, mode=mode), enabled=True) == 0
    for blank in ["  ", None]:
        assert numeric(single, replace(ANSWER, answer=blank), enabled=True) == 0


def test_unavailable(single):
    assert numeric(single, replace(ANSWER, mode="excerpts"), enabled=False) is None


def test_comparison(pair):
    calc = Calculation("ok", [NEW, OLD], Decimal(100000), "USD", "abs(1235000-1135000)", [])
    complete = replace(ANSWER, amounts=[OLD, NEW], calculation=calc, mode="facts")
    assert numeric(pair, complete, enabled=True) == 1
    for bad in (None, replace(calc, value=Decimal(99999)), replace(calc, unit="%"),
                replace(calc, status="conflict"), replace(calc, operands=[NEW])):
        assert numeric(pair, replace(complete, calculation=bad), enabled=True) == 0
    assert numeric(pair, replace(complete, amounts=[NEW]), enabled=True) == 0


def test_text_fallback_after_missing_or_unsupported_lookup(single):
    for status in ("missing", "unsupported"):
        calc = Calculation(status, [], None, "", "", [])
        fallback = replace(ANSWER, calculation=calc)
        assert numeric(single, fallback, enabled=True) == 1
        claimed = replace(calc, value=NEW.value, unit="USD")
        assert numeric(single, replace(ANSWER, calculation=claimed), enabled=True) == 0
    for status in ("conflict", "incompatible"):
        calc = Calculation(status, [], None, "", "", [])
        assert numeric(single, replace(ANSWER, calculation=calc), enabled=True) == 0
