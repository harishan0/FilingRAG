"""Prepare immutable snapshot releases. Keep all materialized evidence under data/."""

import json
import sqlite3
from contextlib import closing
import re
from functools import lru_cache
from dataclasses import asdict
from shutil import copyfile

from filingrag.phase_a.contracts import Filing
from hashlib import sha256
from pathlib import Path

from filingrag.config import DATA_DIR
from filingrag.indexing.store import write_chunks
from filingrag.phase_a.index import REVISIONS


def snapshot_root(name: str) -> Path:
    base = (DATA_DIR / "snapshots").resolve()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Invalid snapshot name")
    root = (base / name).resolve()
    if root.parent != base:
        raise ValueError("Snapshot outside data directory")
    return root


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _release(root: Path) -> dict:
    with (root / "facts.jsonl").open(encoding="utf8") as handle:
        header = json.loads(handle.readline())
    return {"manifest": digest(root / "manifest.json"), "facts": digest(root / "facts.jsonl"),
            "chunks": digest(root / "chunks.jsonl"), "models": REVISIONS,
            "parser": json.loads((root / "manifest.json").read_bytes())["parser"],
            "fact_schema": sha256(_canonical(header)).hexdigest()}


@lru_cache(maxsize=3)
def _verified(root, stamp):
    ready = json.loads((root / "ready.json").read_bytes())
    release = _release(root)
    if (release != json.loads((root / "release.json").read_bytes())
            or ready.get("release") != sha256(_canonical(release)).hexdigest()):
        raise ValueError("Snapshot drift: rebuild in a fresh directory")
    if (root / "facts.sqlite3").exists():
        check_fact_index(root)
    return release


def verify_release(root: Path) -> dict:
    files = ("manifest.json", "release.json", "ready.json", "facts.jsonl", "chunks.jsonl")
    if (root / "facts.sqlite3").exists():
        files += ("facts.sqlite3",)
    try:
        return _verified(root.resolve(), tuple(digest(root / f) for f in files))
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError("Snapshot drift: malformed release") from exc


def seal_release(root: Path, filings, *, expected: dict | None = None) -> dict:
    from filingrag.facts.service import build_facts
    from filingrag.processing.chunking import snapshot_chunks

    if (root / "ready.json").exists():
        raise FileExistsError("Snapshot already sealed")
    chunks = snapshot_chunks(root, filings)
    if not chunks or len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("Empty or duplicate chunks")
    # The v1 public digest pins CRLF on all hosts.
    write_chunks(chunks, root / "chunks.jsonl", newline="\r\n")
    facts_hash = build_facts(root, filings)
    release = _release(root)
    if release["facts"] != facts_hash or expected is not None and expected != release:
        (root / "drift.json").write_bytes(_canonical({"expected": expected, "actual": release}))
        raise ValueError("Release drift: verify parser, model revisions, filing and fact inputs")
    data = _canonical(release)
    (root / "release.json").write_bytes(data)
    (root / "ready.json").write_bytes(_canonical({"release": sha256(data).hexdigest()}))
    return release


def prepare(root: Path, *, pin: Path | None, offline: bool) -> dict:
    from filingrag.ingestion.snapshot import build_snapshot, rebuild_snapshot

    if (root / "ready.json").exists():
        raise FileExistsError("Snapshot already sealed")
    if pin is None:
        rows = build_snapshot(root, offline=offline)
        return seal_release(root, rows)
    if offline:
        verify_release(pin.parent)
    expected = json.loads(pin.with_name("release.json").read_bytes())
    rows = rebuild_snapshot(pin, root, offline=offline)
    return seal_release(root, rows, expected=expected)


def make_subset(history: Path, small: Path) -> list[Filing]:
    """Generate a strict nested snapshot, with fresh indexes from the subset only."""
    from filingrag.ingestion import snapshot

    verify_release(history)
    if small.exists() or small.resolve().is_relative_to(history.resolve()):
        raise FileExistsError("Use a new destination outside the archive")
    pin = snapshot.export_manifest(history)
    rows = [f for f in snapshot.load_filings(history) if "2024-07-01" <= f.filed <= "2026-06-30"]
    if not rows:
        raise ValueError("Empty nested snapshot")
    for folder in ("originals", "text"):
        (small / folder).mkdir(parents=True)
    for f in rows:
        for rel in (f"originals/{f.accession}.html", f"text/{f.accession}.txt"):
            copyfile(history / rel, small / rel)
    _subset_facts(history, small, rows)
    for key in ("originals", "reviews"):
        pin[key] = {f.accession: pin[key][f.accession] for f in rows}
    pin["filings"] = [asdict(f) for f in rows]
    pin["coverage"] = snapshot._coverage(rows)
    (small / "manifest.json").write_bytes(_canonical(pin))
    seal_release(small, rows)
    return rows


def check_fact_index(root: Path) -> None:
    """Compare every queryable SQLite row with the sealed source, including its ID."""
    uri = (root / "facts.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        actual = [dict(row) for row in db.execute("SELECT * FROM facts ORDER BY source_id")]
    with (root / "facts.jsonl").open(encoding="utf8") as stream:
        next(stream)
        expected = [json.loads(line) for line in stream]
    if expected != actual:
        raise ValueError("Fact index drift: rebuild SQLite from the verified archive")


def _subset_facts(history, small, rows):
    from filingrag.facts.normalize import canonical
    accessions = {f.accession for f in rows}
    with (history / "facts.jsonl").open("rb") as source, (small / "facts.jsonl").open("xb") as dest:
        header = json.loads(next(source))
        header["filings"] = sorted(sha256(canonical(asdict(f))).hexdigest() for f in rows)
        dest.write(canonical(header) + b"\n")
        for line in source:
            if json.loads(line)["accession"] in accessions:
                dest.write(line)
