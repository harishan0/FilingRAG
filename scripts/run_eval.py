"""Run baseline vs full evaluation and emit comparison tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from filingrag.config import EVAL_RESULTS_DIR, ensure_dirs
from filingrag.eval.dataset import load_questions
from filingrag.eval.runner import compare_pipelines, run_eval, write_comparison_table
from filingrag.pipeline.baseline import BaselinePipeline

app = typer.Typer(add_completion=False, help="Evaluate FilingRAG baseline vs full pipeline.")


def _load_full_pipeline():
    try:
        from filingrag.pipeline.full import FullPipeline

        return FullPipeline()
    except ImportError as exc:
        typer.echo(f"[eval] full pipeline unavailable ({exc}); skipping full run")
        return None


@app.command()
def main(
    pipeline: str = typer.Option("both", "--pipeline", help="baseline | full | both"),
    limit: int = typer.Option(0, "--limit", help="Limit number of eval questions (0 = all)."),
) -> None:
    ensure_dirs()
    questions = load_questions()
    if limit > 0:
        questions = questions[:limit]
    if not questions:
        typer.echo("No evaluation questions found.")
        raise typer.Exit(1)

    pipeline = pipeline.lower().strip()
    if pipeline not in {"baseline", "full", "both"}:
        typer.echo(f"Unknown pipeline: {pipeline}")
        raise typer.Exit(1)

    baseline_scores: dict[str, float] | None = None
    full_scores: dict[str, float] | None = None

    if pipeline in {"baseline", "both"}:
        baseline_pipe = BaselinePipeline()
        _, baseline_scores = run_eval(baseline_pipe.run, questions, "baseline")

    if pipeline in {"full", "both"}:
        full_pipe = _load_full_pipeline()
        if full_pipe is None:
            if pipeline == "full":
                raise typer.Exit(1)
        else:
            _, full_scores = run_eval(full_pipe.run, questions, "full")

    if pipeline == "both":
        if baseline_scores is None or full_scores is None:
            typer.echo("[eval] Cannot compare pipelines without both baseline and full scores.")
            raise typer.Exit(1)
        comparison = compare_pipelines(baseline_scores, full_scores)
        comparison["n_questions"] = len(questions)
        write_comparison_table(
            comparison,
            EVAL_RESULTS_DIR / "comparison.md",
            EVAL_RESULTS_DIR / "comparison.csv",
        )
        (EVAL_RESULTS_DIR / "comparison.json").write_text(
            json.dumps(comparison, indent=2),
            encoding="utf-8",
        )
        typer.echo(json.dumps(comparison, indent=2))
    elif baseline_scores is not None:
        typer.echo(json.dumps({"baseline": baseline_scores, "n_questions": len(questions)}, indent=2))
    elif full_scores is not None:
        typer.echo(json.dumps({"full": full_scores, "n_questions": len(questions)}, indent=2))

    typer.echo(f"Results under {EVAL_RESULTS_DIR}")


if __name__ == "__main__":
    app()
