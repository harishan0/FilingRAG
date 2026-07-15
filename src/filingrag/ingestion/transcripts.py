"""Earnings call transcript ingestion with Motley Fool -> Seeking Alpha -> IR/manual fallback."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import yaml
from bs4 import BeautifulSoup

from filingrag.config import (
    MANUAL_TRANSCRIPTS_DIR,
    RAW_TRANSCRIPTS_DIR,
    TICKERS_CONFIG,
    TRANSCRIPT_QUARTERS,
    ensure_dirs,
)
from filingrag.ingestion.parsers import clean_transcript_text, extract_transcript_sections, slugify
from filingrag.schemas import DocumentRecord, ManifestEntry

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; FilingRAG/0.1; +https://github.com/harishan0/FilingRAG)"
}


def load_tickers() -> list[dict]:
    with TICKERS_CONFIG.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["tickers"]


def _company_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _try_motley_fool(ticker: str, company_name: str) -> list[tuple[str, str, str]]:
    """Return list of (fiscal_period, url, html_text). Best-effort Motley Fool scrape."""
    results: list[tuple[str, str, str]] = []
    slug = _company_slug(company_name)
    # Motley Fool earnings page patterns vary; try a few common URLs
    search_urls = [
        f"https://www.fool.com/quote/{ticker.lower()}/",
        f"https://www.fool.com/earnings/{slug}/",
    ]
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True, headers=HEADERS) as client:
            for url in search_urls:
                try:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        continue
                    soup = BeautifulSoup(resp.text, "lxml")
                    links = []
                    for a in soup.find_all("a", href=True):
                        href = a["href"]
                        text = (a.get_text() or "").lower()
                        if "transcript" in text or "earnings-call-transcript" in href:
                            if href.startswith("/"):
                                href = "https://www.fool.com" + href
                            links.append(href)
                    for href in links[:TRANSCRIPT_QUARTERS]:
                        tr = client.get(href)
                        if tr.status_code == 200 and len(tr.text) > 2000:
                            period = _guess_period_from_url(href)
                            results.append((period, href, tr.text))
                    if results:
                        break
                except Exception:
                    continue
    except Exception:
        pass
    return results


def _guess_period_from_url(url: str) -> str:
    m = re.search(r"q([1-4]).*?20(\d{2})", url, re.I)
    if m:
        return f"Q{m.group(1)}-20{m.group(2)}"
    m = re.search(r"20(\d{2})", url)
    if m:
        return f"Q?-20{m.group(1)}"
    return "unknown"


def _try_seeking_alpha(ticker: str) -> list[tuple[str, str, str]]:
    """Best-effort Seeking Alpha free transcript pages."""
    results: list[tuple[str, str, str]] = []
    url = f"https://seekingalpha.com/symbol/{ticker}/earnings/transcripts"
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True, headers=HEADERS) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return results
            soup = BeautifulSoup(resp.text, "lxml")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "earnings-call-transcript" not in href:
                    continue
                if href.startswith("/"):
                    href = "https://seekingalpha.com" + href
                tr = client.get(href)
                if tr.status_code == 200 and len(tr.text) > 2000:
                    results.append((_guess_period_from_url(href), href, tr.text))
                if len(results) >= TRANSCRIPT_QUARTERS:
                    break
    except Exception:
        pass
    return results


def _load_manual(ticker: str) -> list[tuple[str, str, str]]:
    """Load manually placed transcript files: {ticker}_Qn-YYYY.txt"""
    results: list[tuple[str, str, str]] = []
    MANUAL_TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(MANUAL_TRANSCRIPTS_DIR.glob(f"{ticker}_*.txt")):
        m = re.search(r"_(Q[1-4]-\d{4})", path.stem, re.I)
        period = m.group(1).upper() if m else path.stem
        text = path.read_text(encoding="utf-8", errors="ignore")
        results.append((period, str(path), text))
    return results


def fetch_ticker_transcripts(ticker: str, company_name: str, dry_run: bool = False) -> list[ManifestEntry]:
    ensure_dirs()
    entries: list[ManifestEntry] = []

    if dry_run:
        for i in range(2):
            doc_id = f"{ticker}_earnings_call_dryrun_{i}"
            entries.append(
                ManifestEntry(
                    doc_id=doc_id,
                    ticker=ticker,
                    doc_type="earnings_call",
                    fiscal_period="dry-run",
                    filed_date="",
                    source_path=str(RAW_TRANSCRIPTS_DIR / ticker / doc_id),
                    status="dry_run",
                    ingest_source="transcripts",
                )
            )
        return entries

    # Check cache first
    ticker_dir = RAW_TRANSCRIPTS_DIR / ticker
    cached = list(ticker_dir.glob("*/text.txt")) if ticker_dir.exists() else []
    if len(cached) >= 2:
        for text_path in cached:
            meta_path = text_path.parent / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            entries.append(
                ManifestEntry(
                    doc_id=meta.get("doc_id", text_path.parent.name),
                    ticker=ticker,
                    doc_type="earnings_call",
                    fiscal_period=meta.get("fiscal_period", "unknown"),
                    filed_date=meta.get("filed_date", ""),
                    source_path=str(text_path),
                    status="cached",
                    ingest_source=meta.get("ingest_source", "cached"),
                )
            )
        return entries

    fetched: list[tuple[str, str, str, str]] = []  # period, url, raw, source

    for period, url, raw in _try_motley_fool(ticker, company_name):
        fetched.append((period, url, raw, "motley_fool"))
    if len(fetched) < 2:
        for period, url, raw in _try_seeking_alpha(ticker):
            fetched.append((period, url, raw, "seeking_alpha"))
    if len(fetched) < 2:
        for period, url, raw in _load_manual(ticker):
            fetched.append((period, url, raw, "manual"))

    # Deduplicate by period
    seen = set()
    unique: list[tuple[str, str, str, str]] = []
    for item in fetched:
        if item[0] in seen:
            continue
        seen.add(item[0])
        unique.append(item)

    if not unique:
        entries.append(
            ManifestEntry(
                doc_id=f"{ticker}_earnings_call_missing",
                ticker=ticker,
                doc_type="earnings_call",
                fiscal_period="missing",
                filed_date="",
                source_path=str(MANUAL_TRANSCRIPTS_DIR),
                status="missing",
                ingest_source="none",
            )
        )
        return entries

    for period, url, raw, source in unique[:TRANSCRIPT_QUARTERS]:
        is_html = raw.lstrip().startswith("<") or "<html" in raw[:500].lower()
        text = clean_transcript_text(raw, is_html=is_html) if is_html or source != "manual" else clean_transcript_text(raw, is_html=False)
        doc_id = f"{ticker}_earnings_call_{period}"
        out_dir = RAW_TRANSCRIPTS_DIR / ticker / doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        text_path = out_dir / "text.txt"
        meta_path = out_dir / "meta.json"
        text_path.write_text(text, encoding="utf-8")
        meta = {
            "doc_id": doc_id,
            "ticker": ticker,
            "doc_type": "earnings_call",
            "fiscal_period": period,
            "filed_date": "",
            "source_url": url,
            "ingest_source": source,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        entries.append(
            ManifestEntry(
                doc_id=doc_id,
                ticker=ticker,
                doc_type="earnings_call",
                fiscal_period=period,
                filed_date="",
                source_path=str(text_path),
                status="ok",
                ingest_source=source,
            )
        )
    return entries


def load_document_records() -> list[DocumentRecord]:
    ensure_dirs()
    docs: list[DocumentRecord] = []
    if not RAW_TRANSCRIPTS_DIR.exists():
        return docs
    for text_path in RAW_TRANSCRIPTS_DIR.rglob("text.txt"):
        meta_path = text_path.parent / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        text = text_path.read_text(encoding="utf-8")
        ticker = meta.get("ticker", text_path.parts[-3] if len(text_path.parts) >= 3 else "UNK")
        period = meta.get("fiscal_period", "unknown")
        doc_id = meta.get("doc_id", text_path.parent.name)
        sections = extract_transcript_sections(text)
        for title, body in sections:
            docs.append(
                DocumentRecord(
                    doc_id=f"{doc_id}_{slugify(title)}",
                    ticker=ticker,
                    cik="",
                    doc_type="earnings_call",
                    fiscal_period=period,
                    filed_date=meta.get("filed_date", ""),
                    section=title,
                    source_url=meta.get("source_url", ""),
                    source_path=str(text_path),
                    text=body,
                    ingest_source=meta.get("ingest_source", "transcripts"),
                )
            )
    return docs


def fetch_all(dry_run: bool = False, tickers: list[str] | None = None) -> list[ManifestEntry]:
    all_entries: list[ManifestEntry] = []
    for row in load_tickers():
        if tickers and row["ticker"] not in tickers:
            continue
        print(f"[Transcripts] Fetching {row['ticker']}...")
        all_entries.extend(fetch_ticker_transcripts(row["ticker"], row["name"], dry_run=dry_run))
    return all_entries
