"""Reproducible Phase A experiments. No generator is invoked without --include-online."""
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from filingrag.eval import experiment

LABELS = ROOT / "eval" / "phase_a"
OUTPUT = ROOT / "data" / "phase_a"
app = typer.Typer(no_args_is_help=True)


def _snapshot(name):
    from filingrag.phase_a.archive import snapshot_root

    return snapshot_root(name)


def _settings(lexical):
    from filingrag.config import LLM_MODEL
    from filingrag.generation.verified import PROMPT

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    dirty = subprocess.check_output(["git", "diff", "HEAD", "--", "src", "scripts"], cwd=ROOT)
    return dict(git_sha=revision.strip(), diff_sha256=sha256(dirty).hexdigest(),
                generator=LLM_MODEL, temperature=0, prompt_sha256=sha256(PROMPT.encode()).hexdigest(),
                retriever="bm25+statement" if lexical else "bm25+dense", reranker=None if lexical else "bge",
                candidates=50, final_k=10, offline_retries=0, online_retries=0)


@app.command()
def freeze(snapshot: str = "history"):
    """Validate and seal the independently reviewed development and held labels."""
    from filingrag.eval.labels import freeze as seal

    result = seal(LABELS, _snapshot(snapshot))
    typer.echo(json.dumps(result["counts"], sort_keys=True))


@app.command()
def pilot(snapshot: str = "history", small: str = "small", include_online: bool = False,
          lexical: bool = False):
    """Run development trials. --lexical is a separate offline BM25 diagnostic."""
    from filingrag.phase_a.service import run

    target = experiment.pilot(LABELS, OUTPUT, _snapshot(snapshot), _snapshot(small),
                              run, _settings(lexical), include_online=include_online, lexical=lexical)
    typer.echo(f"Completed development trials in {target.name}")


@app.command()
def locked(snapshot: str = "history", small: str = "small", include_online: bool = False):
    """Run the private benchmark once after confirming both input files exist."""
    # Check presence only. The runner still takes the lock before reading either file.
    if not all((LABELS / name).is_file() for name in ("held.jsonl", "held.reviews.jsonl")):
        raise typer.BadParameter("Missing private benchmark inputs. Use pilot for development.")
    from filingrag.phase_a.service import run

    experiment.locked(LABELS, OUTPUT, _snapshot(snapshot), _snapshot(small),
                      run, _settings(False), include_online=include_online)
    typer.echo("Completed held trials")


@app.command()
def summarize(snapshot: str = "history", lexical: bool = False):
    """Summarize saved trials and optional independent judgments without rerunning retrieval."""
    from filingrag.eval.aggregate import summarize as aggregate

    if snapshot != "history":
        raise typer.BadParameter("The Phase A comparison uses history as the reference snapshot.")
    sealed = (LABELS / "freeze.json").exists()
    target = OUTPUT / ("pilot-lexical" if lexical else experiment.RELEASE if sealed else "pilot")
    rows, metadata = experiment.saved(target)
    path = target / "judgments.jsonl"
    reviews = experiment.read_rows(path) if path.exists() else []
    summary = aggregate(rows, reviews, metadata)
    (target / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    typer.echo(f"Saved {summary['status']} summary in {target.name}")


if __name__ == "__main__":
    app()
