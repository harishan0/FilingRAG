"""Resolve fiscal requirements only against the cutoff-eligible snapshot."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

from filingrag.agents.periods import Need, parse_needs
from filingrag.phase_a.contracts import Filing, Request


@dataclass(frozen=True)
class Slot:
    ticker: str
    period: str
    filing: Filing | None
    form: str | None = None


@dataclass
class Route:
    eligible: list[Filing]
    slots: list[Slot]
    missing: list[str]


def _is_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except (ValueError, TypeError):
        return False


_MONTHS = {}
for number, name in enumerate(
    "january february march april may june july august september october november december".split(), 1
):
    _MONTHS[name] = _MONTHS[name[:3]] = number
_MONTHS["sept"] = 9

# Match cutoff cues independently of the date so malformed dates fail closed.
_CUTOFF = re.compile(
    r"""\b(?:
        (?:(?:using|based\s+on|according\s+to|from)\s+)?(?:only\s+)?(?:the\s+)?(?:sec\s+)?
        filings?\s+(?:(?:available|filed|published|submitted)\s+)?
        (?:as[-\s]+of|through|by|on(?:\s+or\s+before)?|up\s+to)
      | (?:filed|available|submitted)\s+(?:as[-\s]+of|through|by|on(?:\s+or\s+before)?)
      | as[-\s]+of
    )\b\s*:?\s*""",
    re.I | re.X,
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_MONTH = r"[a-z]+\.?"
_CUTOFF_DATE = re.compile(
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|(?:{_MONTH}\s+{_DAY}|{_DAY}\s+{_MONTH}),?\s+\d{{4}})"
    r"(?![\w/-])",
    re.I,
)


def _cutoff_date(value: str) -> date:
    if "-" in value:
        return date.fromisoformat(value)
    first, second, year = value.lower().replace(",", "").replace(".", "").split()
    month, day = (second, first) if first[0].isdigit() else (first, second)
    if day.isdigit():
        number = int(day)
    else:
        number = int(day[:-2])
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
        if day[-2:] != ("th" if 11 <= number <= 13 else suffix):
            raise ValueError("invalid ordinal")
    return date(int(year), _MONTHS[month], number)


def effective_request(request: Request) -> Request:
    """Strip inline filing cutoffs without mutating the original logged request."""
    if not _is_date(request.as_of):
        raise ValueError("as_of must be a valid date in YYYY-MM-DD format")
    cutoff = request.as_of
    parts = []
    start = 0
    for cue in _CUTOFF.finditer(request.question):
        match = _CUTOFF_DATE.match(request.question, cue.end())
        if not match:
            raise ValueError("invalid as_of date in question")
        try:
            cutoff = min(cutoff, _cutoff_date(match[0]).isoformat())
        except (KeyError, ValueError):
            raise ValueError("invalid as_of date in question") from None
        parts.append(request.question[start:cue.start()].rstrip(" ,"))
        start = match.end()
    if not parts:
        return request
    parts.append(request.question[start:].lstrip(" ,"))
    question = " ".join(" ".join(parts).split()).strip(" ,:;")
    question = re.sub(r"\s+([?.!,;:])", r"\1", question)
    return Request(question, cutoff, request.arm)


def _known_focus(row: Filing) -> bool:
    allowed = ("FY",) if row.form == "10-K" else ("Q1", "Q2", "Q3")
    return (
        isinstance(row.fy, int) and 1000 <= row.fy <= 9999 and row.fp in allowed
        and _is_date(row.end) and row.end <= row.filed
    )


def _period(need: Need) -> str:
    if need.fy is not None:
        prefix = "" if need.fp == "FY" else f"{need.fp}-"
        return f"{prefix}FY{need.fy}"
    return need.end or ("latest" if need.latest else "any")


def _diagnostic(eligible: list[Filing], oracle: list[str]) -> Route:
    """Known accessions bypass interpretation only. Reject a bad set as a unit."""
    rows = []
    for accession in oracle:
        matches = [f for f in eligible if f.accession == accession]
        if len(matches) != 1 or not _known_focus(matches[0]):
            return Route(eligible, [], ["request:ineligible oracle accession"])
        rows.append(matches[0])
    counts = Counter(f.ticker for f in rows)
    if not rows or len(set(oracle)) != len(rows) or len(counts) > 2 or max(counts.values()) > 2:
        return Route(eligible, [], ["request:invalid oracle scope or limit"])
    slots = [Slot(f.ticker, _period(Need(f.ticker, f.fy, f.fp)), f, f.form) for f in rows]
    return Route(eligible, slots, [])


def _match(need: Need, candidates: list[Filing]) -> tuple[Filing | None, str]:
    if not candidates:
        return None, "unavailable"
    if _period(need) == "any":
        return None, ""  # Narrative search covers all eligible history in this scope.
    if need.latest:
        # Select the greatest end before checking focus to prevent silent fallback.
        if any(not _is_date(f.end) for f in candidates):
            return None, "unknown period end"
        end = max(f.end for f in candidates)
        candidates = [f for f in candidates if f.end == end]
    matches = [
        f for f in candidates
        if (need.end is None or need.end == f.end)
        and (need.fy is None or (need.fy, need.fp) == (f.fy, f.fp))
    ]
    if not matches:
        return None, "unavailable"
    if len(matches) > 1:
        return None, "ambiguous: clarify fiscal year or exact period end"
    if not _known_focus(matches[0]):
        return None, "unknown or conflicting fiscal focus"
    return matches[0], ""


def resolve(request: Request, filings: list[Filing], *, oracle: list[str] | None = None) -> Route:
    request = effective_request(request)
    cutoff = min(request.as_of, "2026-06-30")
    eligible = [
        f for f in filings if f.form in ("10-K", "10-Q") and f.accession
        and _is_date(f.filed) and "2021-07-01" <= f.filed <= cutoff
    ]
    if oracle is not None:
        return _diagnostic(eligible, oracle)
    try:
        needs = parse_needs(request.question)
    except ValueError as exc:
        return Route(eligible, [], [f"request:{exc}"])

    route = Route(eligible, [], [])
    for need in needs:
        candidates = [
            f for f in eligible
            if need.ticker == f.ticker and (not need.form or need.form == f.form)
        ]
        filing, reason = _match(need, candidates)
        period = _period(need)
        route.slots.append(Slot(need.ticker, period, filing, need.form))
        if reason:
            route.missing.append(f"{need.ticker}/{period}:{reason}")
    return route
