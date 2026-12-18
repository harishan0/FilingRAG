"""Read fiscal focus from inline DEI facts before extracting visible evidence."""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from dataclasses import replace
from datetime import date
from hashlib import sha256

import bs4
import lxml.etree
from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

from filingrag.ingestion.parsers import normalize_whitespace
from filingrag.phase_a.contracts import Filing

PARSER = (f"inline-v1 bs4={bs4.__version__} lxml={lxml.etree.LXML_VERSION} "
          f"libxml2={lxml.etree.LIBXML_VERSION}")
_DEI = re.compile(r"https?://(?:xbrl\.sec\.gov|xbrl\.us)/dei/[^/]+/?", re.I)
_HIDDEN = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.I)
_SKIP = {"head", "script", "style", "noscript", "ix:header", "ix:hidden"}
_BLOCKS = {
    "br", "p", "div", "li", "td", "th", "tr", "table", "section", "hr", "pre",
    "h1", "h2", "h3", "h4", "h5", "h6",
}
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def _dei(fact: Tag, prefix: str) -> bool:
    """Resolve a QName where it occurs, including nonstandard DEI aliases."""
    key = "xmlns:" + prefix
    node = fact
    while node:
        if key in node.attrs:
            return bool(_DEI.fullmatch(node[key]))
        node = node.parent
    return prefix == "dei"  # HTML fragments may omit the namespace declaration.


def _metadata(soup: BeautifulSoup) -> dict[str, set[str]]:
    values = defaultdict(set)
    for fact in soup.find_all(["ix:nonnumeric", "ix:nonfraction"]):
        prefix, _, field = fact.get("name", "").lower().partition(":")
        if not field.startswith("document") or not _dei(fact, prefix):
            continue
        if fact.get("xsi:nil", "").lower() in {"true", "1"}:
            continue
        value = " ".join(fact.get_text().split()).upper()
        values[field].add(value)
    return values


def _date(value: str) -> str:
    """Allow ISO, numeric US dates and English month names independent of locale."""
    if match := re.fullmatch(r"([A-Z]+)\.? (\d{1,2}),? (\d{4})", value):
        month, day, year = match.groups()
        return date(int(year), _MONTHS.index(month[:3].lower()) + 1, int(day)).isoformat()
    if match := re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", value):
        month, day, year = map(int, match.groups())
        return date(year, month, day).isoformat()
    return date.fromisoformat(value).isoformat()


def _focus(filing: Filing, values: dict[str, set[str]]) -> tuple[int | None, str | None, list[str]]:
    notes = []

    def unique(field, convert=str):
        try:
            found = {convert(value) for value in values[field.lower()]}
        except ValueError:
            notes.append(f"Malformed {field}")
            return None
        if len(found) != 1:
            reason = "Conflicting" if found else "Missing"
            notes.append(f"{reason} {field}")
            return None
        return found.pop()

    form = unique("DocumentType")
    end = unique("DocumentPeriodEndDate", _date)
    year = unique("DocumentFiscalYearFocus")
    period = unique("DocumentFiscalPeriodFocus")
    if form is not None and form != filing.form:
        notes.append("DocumentType contradicts submissions")
    if end is not None and end != filing.end:
        notes.append("DocumentPeriodEndDate contradicts submissions")
    if year is not None and not re.fullmatch("[1-9][0-9]{3}", year):
        notes.append("Malformed DocumentFiscalYearFocus")
    allowed = {"FY"} if filing.form == "10-K" else {"Q1", "Q2", "Q3"}
    if period is not None and period not in allowed:
        notes.append("Invalid DocumentFiscalPeriodFocus for form")
    if notes:
        return None, None, notes
    return int(year), period, []


def _visible(node: Tag):
    """Separate blocks and table cells but keep inline words and signs together."""
    for child in node.children:
        if type(child) is NavigableString:
            yield str(child)
        elif isinstance(child, Tag):
            if child.name in _SKIP or "hidden" in child.attrs or _HIDDEN.search(child.get("style", "")):
                continue
            if child.name in _BLOCKS:
                yield "\n"
            yield from _visible(child)
            if child.name in _BLOCKS:
                yield "\n"


def parse_filing(filing: Filing, raw: bytes) -> tuple[Filing, bytes, list[str]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(raw, "lxml", from_encoding="utf-8")
    fy, fp, notes = _focus(filing, _metadata(soup))
    text = normalize_whitespace("".join(_visible(soup)).replace("\xa0", " ")).encode()
    if not text:
        raise ValueError("empty filing evidence")
    row = replace(filing, fy=fy, fp=fp, sha256=sha256(text).hexdigest())
    return row, text, notes
