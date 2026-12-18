import importlib.util
import json
from pathlib import Path

from typer.testing import CliRunner

from filingrag.phase_a.contracts import Run, Selection
from filingrag.schemas import PipelineResult


def test_cli(monkeypatch):
    spec = importlib.util.spec_from_file_location("query", Path(__file__).parents[1] / "scripts/query.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cli = CliRunner()
    monkeypatch.setattr(module.BaselinePipeline, "__init__", lambda self: None)
    monkeypatch.setattr(module.BaselinePipeline, "run", lambda self, q: PipelineResult(
        question=q, answer="legacy", citations=[], chunks_used=[]))
    assert cli.invoke(module.app, ["hello", "--pipeline", "baseline"]).exit_code == 0
    def fake(root, req, **kwargs):
        assert not kwargs["online"] and kwargs["lexical"]
        return Run(Selection([], [], [], [{"as_of": "2025-01-01"}]), None, [], None, [], "excerpts", [], {})
    monkeypatch.setattr("filingrag.phase_a.service.run", fake)
    args = ["hello", "--pipeline", "temporal", "--json"]
    assert cli.invoke(module.app, args).exit_code != 0
    out = cli.invoke(module.app, args + ["--snapshot", "history", "--lexical"])
    assert out.exit_code == 0, out.exception
    assert out.stdout.isascii()
    assert json.loads(out.stdout)["mode"] == "excerpts"

    plain = cli.invoke(module.app, ["hello", "--pipeline", "temporal", "--snapshot", "history", "--lexical"])
    assert "2025-01-01" in plain.stdout
