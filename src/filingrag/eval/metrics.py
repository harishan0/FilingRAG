"""Exact-answer and pre-generation coverage scoring, with distinct denominators."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from filingrag.phase_a.contracts import Amount, Run


def covered(groups: list[set[str]], ranked: list[str]) -> bool:
    top = set(ranked[:10])
    return bool(groups) and all(top.intersection(group) for group in groups)


def _matches(expected: dict, value: Decimal | None, unit: str) -> bool:
    if expected["unit"] != unit or value is None or not value.is_finite():
        return False
    reference = Decimal(expected["value"])
    try:
        scaled = value / Decimal(expected["scale"])
        return scaled.quantize(reference, rounding=ROUND_HALF_UP) == reference
    except InvalidOperation:
        return False


def _complete(expected: list[dict], actual: list[Amount]) -> bool:
    by_period = {(a.metric, a.accession): a for a in actual}
    if len(expected) != len(actual) or len(by_period) != len(actual):
        return False
    for target in expected:
        amount = by_period.get((target["metric"], target["accession"]))
        if not amount or not _matches(target, amount.value, amount.unit):
            return False
    return True


def numeric(label: dict, result: Run, *, enabled: bool) -> int | None:
    """An attempted answer earns a point only for all operands and requested arithmetic."""
    if not enabled or not label.get("amounts"):
        return None
    if result.mode not in ("generated", "facts") or not (result.answer or "").strip():
        return 0
    if not _complete(label["amounts"], result.amounts):
        return 0
    calc = result.calculation
    if calc and calc.status != "ok" and (
            calc.status not in ("missing", "unsupported") or calc.value is not None or label.get("result")):
        return 0
    if label.get("result"):
        if not calc or not _complete(label["amounts"], calc.operands):
            return 0
        return int(_matches(label["result"], calc.value, calc.unit))
    return 1
