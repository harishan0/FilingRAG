"""Shared text-cleaning utilities for ingestion pipelines."""

from __future__ import annotations

import re
from html import unescape

from bs4 import BeautifulSoup


def strip_html(raw: str) -> str:
    """Convert HTML to plain text."""
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return normalize_whitespace(unescape(text))


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace and blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_xbrl_noise(text: str) -> str:
    """Remove common XBRL / filing boilerplate patterns."""
    patterns = [
        r"UNITED STATES\s+SECURITIES AND EXCHANGE COMMISSION",
        r"Table of Contents",
        r"^\s*Page\s+\d+\s*$",
        r"^\s*\d+\s*$",
        r"http[s]?://(?:www\.)?sec\.gov/\S+",
    ]
    for pattern in patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.MULTILINE)
    return normalize_whitespace(text)


def clean_filing_text(raw: str, is_html: bool = True) -> str:
    """Full cleaning pipeline for SEC filing text."""
    text = strip_html(raw) if is_html else raw
    text = strip_xbrl_noise(text)
    return text


def clean_transcript_text(raw: str, is_html: bool = True) -> str:
    """Clean earnings call transcript text."""
    text = strip_html(raw) if is_html else raw
    text = re.sub(r"(?i)operator:.*?(?=\n[A-Z][a-z]+:)", "", text)
    return normalize_whitespace(text)


def extract_sections(text: str) -> list[tuple[str, str]]:
    """Split SEC filing text into (section_title, section_body) pairs."""
    section_pattern = re.compile(
        r"(?m)^(?:ITEM\s+\d+[A-Z]?\.?\s*|PART\s+[IVX]+\s*|"
        r"Risk Factors|Management['\u2019]?s Discussion|MD&A|"
        r"Business Overview|Financial Statements).*?$",
        re.IGNORECASE,
    )
    matches = list(section_pattern.finditer(text))
    if not matches:
        return [("Full Document", text)]

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        title = match.group().strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def extract_transcript_sections(text: str) -> list[tuple[str, str]]:
    """Split transcript by speaker blocks."""
    pattern = re.compile(r"(?m)^([A-Z][A-Za-z .\-']+):\s*(.*)$")
    matches = list(pattern.finditer(text))
    if not matches:
        return [("Transcript", text)]

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        speaker = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.start(2) : end].strip()
        if body:
            sections.append((speaker, body))
    return sections


def slugify(text: str, max_len: int = 40) -> str:
    """Create a filesystem-safe slug from text."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return slug[:max_len] or "section"
