"""Deterministic fiscal requirements for the controlled retrieval arms."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date

from filingrag.agents.router import issuer_mentions


@dataclass(frozen=True)
class Need:
    ticker: str
    fy: int | None = None
    fp: str | None = None
    end: str | None = None
    latest: bool = False
    form: str | None = None


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4,
             "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_NAMED_QUARTER = re.compile(
    r"\b(" + "|".join(_ORDINALS) + r")[-\s]+(fiscal\s+)?quarter\b", re.I
)
_FY = r"(?:fy|fiscal\s+years?|full[- ]years?(?:\s+fy)?)"
_YEAR = r"\d{4}"
_Q = r"q[1-3]"
_TOKEN = re.compile(
    rf"""\b(?:
        (?P<end>\d{{4}}-\d{{1,2}}-\d{{1,2}})
      | (?P<quarter>(?:fiscal\s+)?{_Q}(?:[-\s]+(?:of\s+|in\s+)?(?:{_FY}\s*|fiscal\s+)?{_YEAR})?)
      | (?P<fy>{_FY}\s*{_YEAR}(?:[-\s]+{_Q})?|full[- ]year(?!\s+end))
      | (?P<year>{_YEAR})
      | (?P<duration>annual(?:ly)?|yearly|fiscal\s+year(?!\s+end)|quarterly|quarter(?!\s+end))
      | (?P<form>10-?[kq])
      | (?P<latest>(?:latest|most\s+recent)(?:\s+(?:fiscal\s+)?(?:quarterly|quarter|annual|year))?)
    )\b""",
    re.I | re.X,
)
_CLARIFY = "clarify: specify a fiscal year or exact period end for each issuer"


_COMPARISON = re.compile(r"\b(?:vs\.?|versus|compared?\s+(?:to|with)|against)\s+")


def _validate_comparisons(text: str) -> None:
    """A clause without a known issuer must clearly refer to another period."""
    clauses = _COMPARISON.split(text)
    if len(clauses) == 1 and re.search(r"\bcompare\b", text):
        clauses = re.split(r"\b(?:with|to)\s+", text, maxsplit=1)
    for clause in clauses:
        if issuer_mentions(clause):
            continue
        period = re.sub(r"^(?:compare\s+)?(?:(?:in|for|its|the)\s+)*", "", clause.strip())
        suffix = re.search(r"\bfor\s+([\w.]+)[?.]?$", period)
        if not _TOKEN.match(period) or (suffix and not _TOKEN.match(suffix[1])):
            raise ValueError("unknown issuer or unclear comparison")
    # Coordinated lists allow period shorthand but not stray company names.
    for part in re.split(r"\band\b", text):
        if issuer_mentions(part):
            continue
        if re.search(r"\b(?:inc|incorporated|corp|corporation|co|ltd|limited|llc|plc)\b", part):
            raise ValueError("unknown issuer")
        if re.fullmatch(r"\s*(?:compare\s+)?[a-z]+\s*", part) and _TOKEN.search(text):
            raise ValueError("unknown issuer")
        match = _TOKEN.search(part)
        if match:
            prefix = part[:match.start()].strip()
            # Bare names of any length cannot qualify another issuer's period.
            if prefix and not re.search(
                r"\b(?:compare|for|in|the|its|during|from|to|ended|ending|on|of)$", prefix
            ):
                raise ValueError("unknown issuer or unclear period clause")


def _check_form(need: Need, form: str) -> Need:
    if need.form and need.form != form:
        raise ValueError("conflict: inconsistent filing forms")
    return replace(need, form=form)


def _periods(text: str, ticker: str) -> list[Need]:
    """Parse one issuer clause, combining co-referent form, focus and end."""
    items: list[Need] = []
    previous = 0
    for match in _TOKEN.finditer(text):
        kind, token = match.lastgroup, match[0]
        between = text[previous:match.start()]
        previous = match.end()
        separate = _COMPARISON.search(between) or re.search(r"\b(and|to|or)\b|[;/]", between)
        if not items or separate:
            items.append(Need(ticker))
        current = items[-1]

        if kind in ("fy", "year", "quarter"):
            year = re.search(_YEAR, token)
            quarter = re.search(_Q, token)
            if kind == "year" and (len(items) < 2 or items[-2].fp != "FY"):
                raise ValueError(_CLARIFY)
            if kind == "quarter" and year and not re.search(r"fiscal|fy", token):
                raise ValueError(_CLARIFY)
            fy = int(year[0]) if year else None
            fp = quarter[0].upper() if quarter else "FY"
            # A fiscal year qualifies an uncoordinated quarter in either order.
            if current.fp and (current.fp == "FY") != (fp == "FY") and "," not in between:
                if current.fy and fy and current.fy != fy:
                    raise ValueError("conflict: fiscal years")
                fp = fp if fp != "FY" else current.fp
                fy = fy or current.fy
            elif current.fp:
                current = Need(ticker)
                items.append(current)
            items[-1] = replace(current, fy=fy, fp=fp)
        elif kind == "end":
            try:
                if date.fromisoformat(token).isoformat() != token:
                    raise ValueError
            except ValueError as exc:
                raise ValueError("invalid period end") from exc
            if current.end:
                current = Need(ticker)
                items.append(current)
            qualifier = re.search(
                r"\b(quarter|year)\s+(?:period\s+)?(?:end(?:ed|ing)?\s+)?(?:on\s+|as\s+of\s+)?$",
                between,
            )
            if qualifier:
                current = _check_form(current, "10-Q" if qualifier[1] == "quarter" else "10-K")
            elif (len(items) > 1 and not current.form and not current.fp
                  and items[-2].end and items[-2].form
                  and re.fullmatch(r"[\s,]*(?:(?:and|to|or|vs\.?|versus|/)\s*(?:for\s+)?)?", between)):
                # A bare coordinated date shares the preceding duration. An
                # explicit year or quarter on the second clause takes priority.
                current = _check_form(current, items[-2].form)
            items[-1] = replace(current, end=token)
        elif kind == "duration":
            form = "10-Q" if token.startswith("quarter") else "10-K"
            items[-1] = _check_form(current, form)
        elif kind == "latest":
            if token.endswith(("quarter", "quarterly")):
                current = _check_form(current, "10-Q")
            elif token.endswith(("year", "annual")):
                current = _check_form(current, "10-K")
            items[-1] = replace(current, latest=True)
        else:
            items[-1] = _check_form(current, "10-" + token[-1].upper())

    years = {n.fy for n in items if n.fy is not None}
    for i, need in enumerate(items):
        if need.fp and need.fy is None:
            if len(years) != 1:
                raise ValueError(_CLARIFY)
            items[i] = replace(need, fy=next(iter(years)))
        if need.latest and (need.end or need.fp):
            raise ValueError("conflict: latest and explicit period")
        if need.fp and need.form and (need.fp == "FY") != (need.form == "10-K"):
            raise ValueError("conflict: fiscal period and form")
    if not items and re.search(r"\b(fy\d*|fiscal|full[- ]year|quarter ended)\b", text):
        raise ValueError(_CLARIFY)
    return items or [Need(ticker)]


def parse_needs(question: str) -> list[Need]:
    """Share coordinated periods across issuers, but never across paired clauses."""
    # Normalize before locating issuers so offsets still delimit the right clauses.
    question = _NAMED_QUARTER.sub(
        lambda m: (m[2] or "") + f"Q{_ORDINALS[m[1].lower()]}", question
    )
    if re.search(r"\b(?:ttm|ytd|trailing|year[- ]to[- ]date)\b", question, re.I):
        raise ValueError("unsupported duration")
    question = re.sub(r"\b(?:three|3)[- ]months?\b", "quarter", question, flags=re.I)
    question = re.sub(r"\b(?:twelve|12)[- ]months?\b", "year", question, flags=re.I)
    if re.search(r"\bmonths?\b", question, re.I):
        raise ValueError("unsupported duration")
    # An excluded period is never an additional operand. Only an earlier
    # quarter of an explicitly requested standalone quarter is unambiguous.
    exclusion = re.search(r"\bexcluding\s+(?:the\s+)?(?:fiscal\s+)?q([1-4])\b", question, re.I)
    if exclusion:
        if question[exclusion.end():].strip(" .,?!"):
            raise ValueError(_CLARIFY)
        question = question[:exclusion.start()].rstrip(" ,")
    mentions = issuer_mentions(question)
    tickers = list(dict.fromkeys(t for _, _, t in mentions))
    if not tickers:
        raise ValueError("unknown issuer")
    if len(tickers) > 2:
        raise ValueError("issuer limit exceeded")
    text = question.lower()
    if re.search(
        r"\b(q(?![123]\b)\d+|h[12]|(?:first|second)[- ]half|10-?[kq]/a|8-?k|20-?f|6-?k)\b",
        text,
    ):
        raise ValueError("unsupported period or filing form")
    if re.search(r"\bfy(?!\s*\d{4}\b)\d*\b", text):
        raise ValueError(_CLARIFY)
    _validate_comparisons(text)
    if re.search(r"\bcalendar\b", text):
        if re.search(r"\bfy\s*\d|\bfiscal\b", text):
            raise ValueError("conflict: fiscal and calendar")
        raise ValueError(_CLARIFY)

    # "META and NVDA FY2025" and "FY2025 for META and NVDA" share a list.
    # In paired clauses the first period determines which side owns each issuer.
    clauses = [(ticker, text) for ticker in tickers]
    if len(tickers) == 2:
        first, second = tickers
        right = next(start for start, _, t in mentions if t == second)
        if any(start > right and t == first for start, _, t in mentions):
            raise ValueError(_CLARIFY)
        left = mentions[0][1]
        if _TOKEN.search(text[left:right]):
            boundary = left if _TOKEN.search(text[:mentions[0][0]]) else right
            clauses = [(first, text[:boundary]), (second, text[boundary:])]
            if not all(_TOKEN.search(clause) for _, clause in clauses):
                raise ValueError(_CLARIFY)
    needs = list(dict.fromkeys(n for t, clause in clauses for n in _periods(clause, t)))
    if any(sum(n.ticker == t for n in needs) > 2 for t in tickers):
        raise ValueError("period limit exceeded")
    if exclusion and (len(needs) != 1 or needs[0].fp not in {"Q1", "Q2", "Q3"}
                      or int(needs[0].fp[1]) <= int(exclusion[1])):
        raise ValueError(_CLARIFY)
    return needs
