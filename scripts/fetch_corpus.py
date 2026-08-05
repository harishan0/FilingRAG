"""Idempotent corpus download: SEC filings + earnings transcripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

# Allow running as script without install
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from filingrag.config import MANIFEST_PATH, ensure_dirs
from filingrag.ingestion import sec_edgar, transcripts

app = typer.Typer(add_completion=False, help="Fetch FilingRAG corpus from SEC + transcript sources.")


@app.command()
def main(
    dry_run: bool = typer.Option(False, "--dry-run", help="Plan fetches without downloading."),
    tickers: str = typer.Option("", "--tickers", help="Comma-separated ticker filter (default: all)."),
    skip_sec: bool = typer.Option(False, "--skip-sec", help="Skip SEC filing fetch."),
    skip_transcripts: bool = typer.Option(False, "--skip-transcripts", help="Skip transcript fetch."),
) -> None:
    ensure_dirs()
    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()] or None

    entries = []
    if not skip_sec:
        entries.extend(sec_edgar.fetch_all(dry_run=dry_run, tickers=ticker_list))
    if not skip_transcripts:
        entries.extend(transcripts.fetch_all(dry_run=dry_run, tickers=ticker_list))

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = [e.to_dict() for e in entries]
    out_path = MANIFEST_PATH.with_name("manifest.dry_run.json") if dry_run else MANIFEST_PATH
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ok = sum(1 for e in entries if e.status in {"ok", "cached", "dry_run"})
    missing = sum(1 for e in entries if e.status == "missing")
    errors = sum(1 for e in entries if str(e.status).startswith("error"))
    typer.echo(f"Wrote manifest: {out_path}")
    typer.echo(f"Entries={len(entries)} ok/cached={ok} missing={missing} errors={errors}")


if __name__ == "__main__":
    app()
