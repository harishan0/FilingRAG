"""Smoke tests for synthetic corpus seeding."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def test_seed_synthetic_corpus_writes_manifest_and_docs(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "seed_synthetic_corpus.py"

    spec = importlib.util.spec_from_file_location("seed_synthetic_corpus", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(mod.SAMPLES) >= 10
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    mod.main()

    manifest_path = tmp_path / "data" / "processed" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) == len(mod.SAMPLES)
    assert all(entry["ingest_source"] == "synthetic_demo" for entry in manifest)
    assert (tmp_path / "data" / "raw" / "sec" / "NVDA" / "10-K").exists()
    assert any((tmp_path / "data" / "raw" / "transcripts").rglob("text.txt"))
