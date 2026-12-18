"""Public checkouts must support development without publishing the private benchmark."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner


ROOT = Path(__file__).resolve().parents[1]


def test_release_excludes_local_files(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git is needed to check the publishing rules")
    subprocess.run([git, "init", "--quiet"], cwd=tmp_path, check=True)
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    private = {
        ".env", ".env.development.local", "src/.env.test", ".aws/credentials",
        "local.pem", "id_ed25519", "private.key", "data/snapshots/history/manifest.json",
        "data/phase_a/history-v1/trials.jsonl", "facts.sqlite3", "vectors.faiss",
        "eval/phase_a/held.jsonl", "eval/phase_a/held.reviews.jsonl",
        ".superpowers/sdd/review.diff", ".codex/config.toml", "gitleaks-report.json",
    }
    public = {
        ".env.example", "data/raw/transcripts/manual/README.md", "docs/phase_a_pilot.json",
        "eval/phase_a/freeze.json", "eval/phase_a/dev.jsonl", "eval/phase_a/pins/manifest.json",
    }
    ignored = subprocess.run(
        [git, "-c", "core.excludesFile=" + str(tmp_path / "empty"), "check-ignore", "--",
         *sorted(private | public)], cwd=tmp_path,
        check=True, capture_output=True, text=True,
    )
    assert set(ignored.stdout.splitlines()) == private


@pytest.mark.parametrize("present", [None, "held.jsonl", "held.reviews.jsonl"])
def test_public_checkout_cannot_consume_holdout_lock(tmp_path, monkeypatch, present):
    spec = importlib.util.spec_from_file_location("eval_phase_a", ROOT / "scripts/eval_phase_a.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "LABELS", tmp_path)
    if present:
        (tmp_path / present).touch()
    monkeypatch.setattr(cli.experiment, "locked", lambda *a, **kw: pytest.fail("attempted lock"))
    response = CliRunner().invoke(cli.app, ["locked"])
    assert response.exit_code == 2
    assert "private benchmark" in response.output.lower()
