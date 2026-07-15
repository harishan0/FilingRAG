"""Fetch and parse SEC 10-K / 10-Q filings via edgartools."""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from filingrag.config import (
    RAW_SEC_DIR,
    SEC_10Q_COUNT,
    SEC_REQUEST_DELAY_SEC,
    SEC_USER_AGENT,
    TICKERS_CONFIG,
    ensure_dirs,
)
from filingrag.ingestion.parsers import clean_filing_text, extract_sections, slugify
from filingrag.schemas import DocumentRecord, ManifestEntry


def load_tickers() -> list[dict]:
    with TICKERS_CONFIG.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["tickers"]


def _set_identity() -> None:
    try:
        from edgar import set_identity
        set_identity(SEC_USER_AGENT)
    except Exception:
        pass


def _fiscal_period_from_filing(filing, form: str) -> str:
    report_date = getattr(filing, "report_date", None) or getattr(filing, "filing_date", None)
    if report_date is None:
        return "unknown"
    s = str(report_date)
    year = s[:4]
    if form == "10-K":
        return f"FY{year}"
    month = int(s[5:7]) if len(s) >= 7 else 12
    quarter = (month - 1) // 3 + 1
    return f"Q{quarter}-{year}"


def fetch_ticker_filings(ticker: str, cik: str, dry_run: bool = False) -> list[ManifestEntry]:
    """Fetch latest 10-K and recent 10-Qs for one ticker."""
    ensure_dirs()
    _set_identity()
    entries: list[ManifestEntry] = []

    if dry_run:
        for form in ("10-K", "10-Q"):
            count = 1 if form == "10-K" else SEC_10Q_COUNT
            for i in range(count):
                doc_id = f"{ticker}_{form}_dryrun_{i}"
                entries.append(
                    ManifestEntry(
                        doc_id=doc_id,
                        ticker=ticker,
                        doc_type=form,
                        fiscal_period="dry-run",
                        filed_date="",
                        source_path=str(RAW_SEC_DIR / ticker / form / doc_id),
                        status="dry_run",
                        ingest_source="sec_edgar",
                    )
                )
        return entries

    from edgar import Company

    company = Company(ticker)
    filings_10k = company.get_filings(form="10-K").latest(1)
    filings_10q = company.get_filings(form="10-Q").latest(SEC_10Q_COUNT)

    filing_lists = []
    if filings_10k is not None:
        items = [filings_10k] if not hasattr(filings_10k, "__iter__") else list(filings_10k)
        filing_lists.append(("10-K", items))
    if filings_10q is not None:
        items = list(filings_10q) if hasattr(filings_10q, "__iter__") else [filings_10q]
        filing_lists.append(("10-Q", items))

    for form, filings in filing_lists:
        for filing in filings:
            accession = getattr(filing, "accession_number", None) or getattr(filing, "accession_no", "unknown")
            accession = str(accession).replace(":", "-")
            filed_date = str(getattr(filing, "filing_date", "") or "")
            fiscal = _fiscal_period_from_filing(filing, form)
            out_dir = RAW_SEC_DIR / ticker / form / accession
            text_path = out_dir / "text.txt"
            meta_path = out_dir / "meta.json"
            doc_id = f"{ticker}_{form}_{fiscal}_{accession}"

            if text_path.exists() and meta_path.exists():
                entries.append(
                    ManifestEntry(
                        doc_id=doc_id,
                        ticker=ticker,
                        doc_type=form,
                        fiscal_period=fiscal,
                        filed_date=filed_date,
                        source_path=str(text_path),
                        status="cached",
                        ingest_source="sec_edgar",
                    )
                )
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                html = filing.html() if hasattr(filing, "html") else None
                if callable(html):
                    html = html()
                if not html:
                    html = filing.text() if hasattr(filing, "text") else ""
                    if callable(html):
                        html = html()
                text = clean_filing_text(html if isinstance(html, str) else str(html), is_html=True)
                text_path.write_text(text, encoding="utf-8")
                meta = {
                    "ticker": ticker,
                    "cik": cik,
                    "form": form,
                    "accession": accession,
                    "filed_date": filed_date,
                    "fiscal_period": fiscal,
                    "source_url": getattr(filing, "filing_url", "") or "",
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                entries.append(
                    ManifestEntry(
                        doc_id=doc_id,
                        ticker=ticker,
                        doc_type=form,
                        fiscal_period=fiscal,
                        filed_date=filed_date,
                        source_path=str(text_path),
                        status="ok",
                        ingest_source="sec_edgar",
                    )
                )
            except Exception as exc:
                entries.append(
                    ManifestEntry(
                        doc_id=doc_id,
                        ticker=ticker,
                        doc_type=form,
                        fiscal_period=fiscal,
                        filed_date=filed_date,
                        source_path=str(out_dir),
                        status=f"error: {exc}",
                        ingest_source="sec_edgar",
                    )
                )
            time.sleep(SEC_REQUEST_DELAY_SEC)

    return entries


def load_document_records(entries: list[ManifestEntry] | None = None) -> list[DocumentRecord]:
    """Load cleaned SEC documents from disk into DocumentRecord list."""
    ensure_dirs()
    docs: list[DocumentRecord] = []
    text_files: list[Path] = []
    if entries is None:
        if RAW_SEC_DIR.exists():
            text_files = list(RAW_SEC_DIR.rglob("text.txt"))
    else:
        for entry in entries:
            if entry.status in {"ok", "cached"}:
                text_files.append(Path(entry.source_path))

    for text_path in text_files:
        if not text_path.exists():
            continue
        meta_path = text_path.parent / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        text = text_path.read_text(encoding="utf-8")
        form = meta.get("form", "10-K")
        fiscal = meta.get("fiscal_period", "unknown")
        ticker = meta.get("ticker", "UNK")
        accession = meta.get("accession", text_path.parent.name)
        doc_id = f"{ticker}_{form}_{fiscal}_{accession}"
        sections = extract_sections(text)
        for title, body in sections:
            docs.append(
                DocumentRecord(
                    doc_id=f"{doc_id}_{slugify(title)}",
                    ticker=ticker,
                    cik=meta.get("cik", ""),
                    doc_type=form,  # type: ignore[arg-type]
                    fiscal_period=fiscal,
                    filed_date=meta.get("filed_date", ""),
                    section=title,
                    source_url=meta.get("source_url", ""),
                    source_path=str(text_path),
                    text=body,
                    ingest_source="sec_edgar",
                )
            )
    return docs


def fetch_all(dry_run: bool = False, tickers: list[str] | None = None) -> list[ManifestEntry]:
    all_entries: list[ManifestEntry] = []
    for row in load_tickers():
        if tickers and row["ticker"] not in tickers:
            continue
        print(f"[SEC] Fetching {row['ticker']}...")
        all_entries.extend(fetch_ticker_filings(row["ticker"], row["cik"], dry_run=dry_run))
    return all_entries
