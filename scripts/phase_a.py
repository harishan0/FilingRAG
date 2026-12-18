"""Build or verify a pinned SEC research archive."""

import json
import sys
import time
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from filingrag.config import EVAL_QUESTIONS_PATH
from filingrag.ingestion.snapshot import freeze_legacy, load_filings
from filingrag.phase_a.archive import digest, make_subset, prepare, snapshot_root, verify_release

app = typer.Typer(add_completion=False)


def _legacy(raw: Path | None = None) -> None:
    root = snapshot_root("legacy")
    if raw is not None and not (root / "manifest.json").exists():
        freeze_legacy(raw, root)
    if len(load_filings(root)) != 27 or len(EVAL_QUESTIONS_PATH.read_bytes().splitlines()) != 30:
        raise ValueError("Expected 27 original filings and 30 original questions")
    marker = root / "questions.sha256"
    if raw is not None and not marker.exists():
        marker.write_text(digest(EVAL_QUESTIONS_PATH), encoding="ascii")
    if marker.read_text(encoding="ascii") != digest(EVAL_QUESTIONS_PATH):
        raise ValueError("Legacy questions changed")


@app.command("freeze-legacy")
def freeze(raw: Path = typer.Option(..., exists=True, file_okay=False)):
    """Verify and archive the old SEC directory without modifying it."""
    _legacy(raw)
    typer.echo("Verified 27 legacy filings and 30 questions")


def _prepare(snapshot: str, pin: Path | None, live: bool):
    started = time.monotonic()
    root = snapshot_root(snapshot)
    release = prepare(root, pin=pin, offline=not live)
    typer.echo(json.dumps({"release": release, "seconds": time.monotonic() - started,
                           "bytes": sum(f.stat().st_size for f in root.rglob("*") if f.is_file())}))


@app.command()
def build(snapshot: str = typer.Option(...), live: bool = typer.Option(False, "--live")):
    """Build a new history snapshot. Networking requires --live."""
    _legacy()
    _prepare(snapshot, None, live)


@app.command()
def replay(snapshot: str = typer.Option(...), pin: Path = typer.Option(..., exists=True),
           live: bool = typer.Option(False, "--live")):
    """Rebuild from an archive or fetch only the pinned accessions."""
    _prepare(snapshot, pin, live)


@app.command()
def subset(snapshot: str = typer.Option(...), output: str = typer.Option(...)):
    """Build a two-year subset from the same local archive."""
    rows = make_subset(snapshot_root(snapshot), snapshot_root(output))
    typer.echo(f"Verified {len(rows)} nested filings")


def demo_checks(root, run):
    """Run the development demonstrations offline, separate from benchmark scoring."""
    from filingrag.phase_a.contracts import Request

    def query(question, cutoff="2026-06-30"):
        return run(root, Request(question, cutoff, "grounded"), lexical=True)

    def reported(selection, period, value):
        accessions = {f.accession for f in selection.required
                      if (f.ticker, f.fp, f.fy) == ("META", period, 2025)}
        return any(h.chunk.accession in accessions and value in h.chunk.text
                   and "capital expenditures" in h.chunk.text.lower() for h in selection.ranked)

    capex = "Meta Q3 and FY2025 reported capex"
    meta = query(capex).selection
    nvda = query("NVIDIA quarter ended 2026-04-26").selection
    income = query("Compare META net income FY2024 and FY2025")
    missing = query("Compare META net income FY2025 and FY2026")
    early = query(capex, "2025-12-31").selection
    return {
        "meta": reported(meta, "Q3", "19.37") and reported(meta, "FY", "72.22"),
        "as_of": reported(early, "Q3", "19.37") and bool(early.missing)
                 and all(h.chunk.filed_date <= "2025-12-31" and "72.22" not in h.chunk.text
                         for h in early.ranked),
        "nvda": [(f.ticker, f.fy, f.fp, f.end) for f in nvda.required]
                == [("NVDA", 2027, "Q1", "2026-04-26")],
        "income": income.calculation is not None and income.calculation.value == 1_902_000_000
                  and len({c["accession"] for c in income.citations}) == 2,
        "missing": missing.mode in {"partial", "abstain"}
                   and (missing.calculation is None or missing.calculation.value is None),
    }


def missing_count(mappings, observed):
    checked = {item[2] for group in mappings["checked"].values() for item in group}
    return len((observed ^ checked) | set(mappings["missing"])) or int(not observed)


@app.command()
def diagnose(snapshot: str = typer.Option("history"), summary: Path | None = typer.Option(None, exists=True)):
    """Recheck statements, replay and demos. Optionally write an audited summary beside the original."""
    from filingrag.eval import experiment
    from filingrag.eval.labels import digest as json_digest
    from filingrag.phase_a.reconciliation import reconcile
    from filingrag.phase_a.service import run

    root = snapshot_root(snapshot)
    release = verify_release(root)
    replay = verify_release(snapshot_root("replay")) == release
    mappings = reconcile(root)
    observed = {r["source_id"] for r in experiment.read_rows(root / "facts.jsonl")[1:]}
    missing = missing_count(mappings, observed)
    checks = demo_checks(root, run)
    audit = dict(replay_matches=replay, unverified_mappings=missing, demos_passed=all(checks.values()))
    typer.echo(json.dumps(dict(**audit, observations=len(observed), checks=checks)))
    if not replay or missing or not audit["demos_passed"]:
        raise typer.Exit(1)

    target = ROOT / "data/phase_a" / experiment.RELEASE
    target.mkdir(parents=True, exist_ok=True)
    (root / "mapping_review.json").write_text(json.dumps(mappings), encoding="utf8")
    (target / "diagnostics.json").write_text(
        json.dumps(dict(release=json_digest(release), checks=checks)), encoding="utf8")
    if summary:
        report = json.loads(summary.read_bytes())
        if report.get("manifest") != release["manifest"]:
            raise typer.BadParameter("Summary does not match the verified snapshot")
        path = summary.with_name(summary.stem + ".audited.json")
        path.write_text(json.dumps(report | audit, indent=2, sort_keys=True) + "\n", encoding="utf8")


def _audit_release(root: Path, summary: dict) -> list[str]:
    """Recompute trial counts and require archived evidence for independent checks."""
    from filingrag.eval import experiment
    from filingrag.eval.aggregate import summarize
    from filingrag.eval.labels import digest as json_digest, validate
    from filingrag.indexing.store import read_chunks

    target = ROOT / "data/phase_a" / experiment.RELEASE
    labels = ROOT / "eval/phase_a"
    if not (target / "held.complete").is_file() or not (target / "opened").exists():
        return ["No completed locked trial"]
    rows, metadata = experiment.saved(target)
    release = verify_release(root)
    seal = json.loads((labels / "freeze.json").read_bytes())
    if metadata["seal"] != json_digest(seal) or seal["snapshot"] != json_digest(release):
        return ["Review or snapshot mismatch"]
    ids = set()
    for split in ("dev", "held"):
        items = []
        for key in (split, split + ".reviews"):
            data = experiment.read_rows(labels / (key + ".jsonl"))
            if json_digest(data) != seal["hashes"][key]:
                return ["Unsealed inputs"]
            items.append(data)
        ids.update(l["id"] for l in validate(*items, split, final=True))
    if len(ids) != 60 or {r["id"] for r in rows} != ids:
        return ["Question IDs differ"]
    if any(r["backend"] not in ({"online", "offline"} if metadata["include_online"] else {"offline"})
           for r in rows):
        return ["Mixed scoring backend"]
    judgments = target / "judgments.jsonl"
    audited = summarize(rows, experiment.read_rows(judgments) if judgments.exists() else [], metadata)
    if any(summary.get(k) != v for k, v in audited.items()):
        return ["Trial summary mismatch"]
    chunks = read_chunks(root / "chunks.jsonl")
    if len({c.chunk_id for c in chunks}) != len(chunks):
        return ["Duplicate chunks"]
    if verify_release(snapshot_root("replay")) != release:
        return ["Replay mismatch"]
    evidence = json.loads((target / "diagnostics.json").read_bytes())
    if (evidence.get("release") != json_digest(release)
            or set(evidence.get("checks", {})) != {"meta", "as_of", "nvda", "income", "missing"}
            or any(v is not True for v in evidence["checks"].values())):
        return ["Missing demo checks"]
    mappings = json.loads((root / "mapping_review.json").read_bytes())
    observed = {r["source_id"] for r in experiment.read_rows(root / "facts.jsonl")[1:]}
    if missing_count(mappings, observed):
        return ["Unverified structured observations"]
    return []


def check_release(root: Path, summary: dict) -> list[str]:
    """Return all blockers so incomplete pilots cannot be reported as final runs."""
    required = dict(reviewed=60, future_leaks=0, uncited_numbers=0, invalid_sources=0, replay_matches=True,
                    retrieval_measured=True, lookup_measured=True, unverified_mappings=0,
                    demos_passed=True, status="final", manifest=verify_release(root)["manifest"])
    failures = [key for key, expected in required.items() if summary.get(key) != expected]
    if failures:
        return failures
    try:
        return _audit_release(root, summary)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"Missing or invalid release evidence ({type(exc).__name__})"]


@app.command("check-release")
def check(snapshot: str = typer.Option(...), summary: Path = typer.Option(..., exists=True)):
    """Check a local evaluation summary augmented with the independent release checks."""
    failures = check_release(snapshot_root(snapshot), json.loads(summary.read_bytes()))
    typer.echo(json.dumps({"blockers": failures}))
    if failures:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
