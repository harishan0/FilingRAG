"""CLI: ask a single question against baseline or full pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict
import sys
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from filingrag.pipeline.baseline import BaselinePipeline
from filingrag.pipeline.full import FullPipeline

app = typer.Typer(add_completion=False, help="Query FilingRAG pipelines.")


@app.command()
def main(
    question: str = typer.Argument(..., help="Analytical question over filings/transcripts."),
    pipeline: str = typer.Option("full", "--pipeline", help="full | baseline | temporal | grounded"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON result."),
    snapshot: str = typer.Option("", "--snapshot", help="Sealed Phase A snapshot name."),
    as_of: str = typer.Option("", "--as-of", help="Inclusive filing cutoff YYYY-MM-DD."),
    online: bool = typer.Option(False, "--online", help="Enable model calls for this snapshot."),
    lexical: bool = typer.Option(False, "--lexical", help="BM25 preview without BGE or API calls."),
) -> None:
    """Run one question through the selected pipeline and print the answer."""
    if snapshot:
        from filingrag.phase_a.archive import snapshot_root
        from filingrag.phase_a.contracts import Request
        from filingrag.phase_a.service import run
        try:
            request = Request(question, as_of or "2026-06-30", pipeline)
            output = run(snapshot_root(snapshot), request, online=online, lexical=lexical)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if json_out:
            typer.echo(json.dumps(asdict(output), default=str, ensure_ascii=True, indent=2))
            return
        cutoff = next((e["as_of"] for e in output.selection.events if "as_of" in e), request.as_of)
        typer.echo(f"{pipeline} | {cutoff} | {output.mode}" + (" | BM25 preview" if lexical else ""))
        if output.answer:
            typer.echo(output.answer)
        for reason in output.reasons:
            typer.echo(reason)
        for citation in output.citations:
            typer.echo(f"[{citation['source_id']}] {citation['url']}")
        if output.mode in {"excerpts", "partial"}:
            for hit in output.selection.ranked:
                c = hit.chunk
                typer.echo(f"{c.citation_label()} {c.accession} {c.source_url} [{c.start}:{c.stop}]")
                typer.echo(c.text)
        return
    if as_of or online or lexical or pipeline in {"temporal", "grounded"}:
        raise typer.BadParameter("Use --snapshot NAME for Phase A queries")
    if pipeline == "baseline":
        result = BaselinePipeline().run(question)
    elif pipeline == "full":
        result = FullPipeline().run(question)
    else:
        typer.echo(f"Unknown pipeline: {pipeline}. Use 'full' or 'baseline'.")
        raise typer.Exit(1)

    if json_out:
        typer.echo(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return

    typer.echo(f"Pipeline: {result.pipeline}")
    if result.sub_queries:
        typer.echo(f"Sub-queries: {result.sub_queries}")
    typer.echo(f"Retries: {result.retries}")
    typer.echo("")
    typer.echo(result.answer)
    if result.citations:
        typer.echo("\nCitations:")
        for c in result.citations:
            typer.echo(f"  - {c.label} ({c.chunk_id})")


if __name__ == "__main__":
    app()
