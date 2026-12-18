"""Recognize narrowly defined actuals and calculate comparable USD amounts."""

import re
from collections import Counter
from decimal import localcontext

from filingrag.facts.normalize import eligible, fixed
from filingrag.phase_a.contracts import Amount, Calculation, Filing


_METRICS = {
    "net_income": r"\b(?:signed )?net income(?: or loss)?\b",
    "revenue": r"\b(?:net )?revenues?\b",
    "cash_ppe": (
        r"\bcash (?:(?:did )?spend on |spent on )?purchases of "
        r"(?:pp\s*&\s*e|property(?:,? plant)?,? (?:and|&) equipment)\b"
    ),
}
_PERCENT = r"(?:\bpercent(?:age)? change\b|% *change\b|\bgrowth(?: in percent)?\b)"
_DIFFERENCE = (
    r"\b(?:compare|how far apart|(?:absolute )?(?:dollar )?(?:difference|gap)|"
    r"absolute (?:dollar )?change)\b"
)
_DATE = (
    r"\b(?:january|february|march|april|may|june|july|august|september|october|"
    r"november|december) \d{1,2},? \d{4}\b"
)
# Strip whole phrases so that e.g. excluding taxes still fails closed.
_CONTEXT_PHRASES = (
    r"\b(?:how much|across all businesses|income statement|as well|along with|"
    r"excluding (?:the )?(?:first quarter|(?:earlier|prior|previous) quarters)|"
    r"(?:a )?loss as (?:a )?negative|(?:using|according to) filings(?: available)?|"
    r"year['’]s|(?:first|second|third)[ -](?:fiscal )?quarter)\b"
)

# Permit issuer names as context only. Filing selection belongs to the router.
_ISSUERS = (
    r"\b(?:amzn|amazon(?:\.com)?|avgo|broadcom|duol|duolingo|googl|alphabet|google|"
    r"iren|iris energy|meta(?: platforms)?|mu|micron(?: technology)?|nvda|nvidia|"
    r"smci|super ?micro(?: computer)?)(?: (?:inc|corporation|limited))?\b"
)
_CONTEXT = set("""
    a the please show give provide tell me list find get report reported actual actuals
    what was were is are did for of from to at on as by in between and versus vs
    calculate compute much total consolidated gaap usd us dollars amount amounts
    values value both each respectively during over across through latest fiscal
    quarter quarters quarterly annual year years ended ending end period periods fy
    q1 q2 q3 10-q 10-k alone standalone final earn earned state include figure figures two their its with treat
""".split())


def intent(question: str) -> tuple[str, str] | None:
    """Fail closed on additional measures, unexplained modifiers or operations."""
    text = " ".join(question.casefold().split())
    # The generic percent operation cannot enforce a year-over-year period pair.
    if re.search(r"\b(?:yoy|year\W+(?:over|on)\W+year)\b", text):
        return None
    text = " ".join(re.sub(_ISSUERS + r"(?:['’]s)?", " ", text).split())
    metrics = [key for key, pattern in _METRICS.items() if re.search(pattern, text)]
    if len(metrics) != 1:
        return None
    metric = metrics[0]
    text = re.sub(_METRICS[metric], " ", text)
    text, percent = re.subn(_PERCENT, " ", text)
    text, difference = re.subn(_DIFFERENCE, " ", text)
    if percent and (difference or re.search(r"\b(?:dollars?|usd)\b", text)):
        return None
    text = re.sub(_DATE, " ", text)
    text = re.sub(_CONTEXT_PHRASES, " ", text)
    text = re.sub(r"\bq[123]-(?=(?:fy ?)?\d{4}\b)", " ", text)
    text = re.sub(r"\b(?:fy ?)?\d{4}(?:-\d\d-\d\d)?\b", " ", text)
    if any(token not in _CONTEXT for token in re.findall(r"[\w-]+|[%/+]", text)):
        return None
    return metric, "percent" if percent else "difference" if difference else "values"


def compute(operation: str, filings: list[Filing], amounts: list[Amount]) -> Calculation:
    """Accept one qualified amount per filing, preserving request order for direct values."""
    def reject(reason: str) -> Calculation:
        return Calculation("incompatible", amounts, None, "", "", [reason])

    if not filings or len(filings) != len(amounts):
        return reject("One amount is required for each filing")
    if any(not eligible(f) or f.accession != a.accession for f, a in zip(filings, amounts)):
        return reject("Each amount must match an eligible original filing")
    if len({a.metric for a in amounts}) != 1 or any(
        a.unit != "USD" or not a.value.is_finite() for a in amounts
    ):
        return reject("Expected finite USD amounts for one metric")
    if len({(f.cik, f.end) for f in filings}) != len(filings):
        return reject("Periods must be distinct for each issuer")

    counts = Counter(f.cik for f in filings)
    if operation == "values":
        if len(counts) > 2 or max(counts.values()) > 2:
            return reject("At most two issuers and two periods per issuer are supported")
        scalar = amounts[0].value if len(amounts) == 1 else None
        return Calculation("ok", amounts, scalar, "USD", "values", [])

    if operation not in {"percent", "difference"}:
        return reject("Unknown arithmetic operation")
    if len(filings) != 2 or len(counts) != 1 or filings[0].form != filings[1].form:
        return reject("Comparison requires two annual or two quarterly periods of one issuer")

    operands = amounts if filings[0].end < filings[1].end else amounts[::-1]
    base, later = (a.value for a in operands)
    expression = f"{fixed(later)} - {fixed(base)}"
    with localcontext() as context:
        context.prec = 50
        if operation == "difference":
            return Calculation("ok", operands, abs(later - base), "USD", f"abs({expression})", [])
        if base <= 0:
            return reject("Percentage change requires a positive earlier value")
        result = (later - base) / base * 100
        return Calculation("ok", operands, result, "%", f"({expression}) / {fixed(base)} * 100", [])
