"""CLI: ask a single question against baseline or full pipeline."""

from __future__ import annotations

import json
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
    pipeline: str = typer.Option("full", "--pipeline", help="full | baseline"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON result."),
) -> None:
    """Run one question through the selected pipeline and print the answer."""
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
