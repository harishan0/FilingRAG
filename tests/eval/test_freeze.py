import json
from hashlib import sha256

import pytest

from filingrag.eval.experiment import locked, pilot, saved
from filingrag.eval.aggregate import summarize
from filingrag.eval.labels import freeze
from filingrag.phase_a.contracts import Run, Selection


@pytest.fixture
def valid(tmp_path, dev, held, approvals, history, small):
    for root in (history, small):
        release = {k: sha256((root / path).read_bytes()).hexdigest()
                   for k, path in [("manifest", "manifest.json"), ("chunks", "chunks.jsonl")]}
        (root / "facts.jsonl").write_bytes(b"")
        release.update(models={"BGE": "revision"}, facts=sha256(b"").hexdigest())
        (root / "release.json").write_text(json.dumps(release))

    def write(rows, other, name, incomplete=False):
        folder = tmp_path / name
        folder.mkdir()
        for split, labels in [("dev", rows), ("held", other)]:
            for suffix, data in [("", labels), (".reviews", approvals(labels))]:
                if split == "held" and suffix and incomplete:
                    data.pop()
                (folder / f"{split}{suffix}.jsonl").write_text("".join(
                    json.dumps(r) + "\n" for r in data))
        return folder

    base = write(dev, held, "bench")
    missing = write(dev, held, "missing", True)
    held[0]["question"] = "  " + dev[0]["question"].upper()
    duplicate = write(dev, held, "duplicate")
    return base, missing, duplicate


def test_freeze(valid, history):
    directory, incomplete, duplicate = valid
    result = freeze(directory, history)
    assert result["reviewed"] == 60
    assert json.loads((directory / "freeze.json").read_bytes()) == result
    with pytest.raises(FileExistsError):
        freeze(directory, history)
    for invalid in (incomplete, duplicate):
        with pytest.raises(ValueError):
            freeze(invalid, history)
        assert not (invalid / "freeze.json").exists()


def test_end_to_end(valid, history, small, tmp_path):
    def run(root, request, *, online=False, oracle=None):
        return Run(Selection([], [], [], []), None, [], None, [], "excerpts", [], {})

    directory = valid[0]
    output = tmp_path / "output"
    freeze(directory, history)
    args = directory, output, history, small, run, {"git_sha": "test"}
    target = pilot(*args)
    rows, metadata = saved(target)
    assert summarize(rows, [], metadata)["status"] == "pilot"
    locked(*args)
    rows, metadata = saved(target)
    result = summarize(rows, [], metadata)
    assert result["status"] == "final" and result["reviewed"] == 60
    assert result["generated_comparison"] == "unrun"
    without_diagnostic = [row for row in rows if not (
        row["split"] == "held" and row["arm"] == "oracle" and row["id"] == "held-0")]
    assert summarize(without_diagnostic, [], metadata)["status"] == "pilot"
    with pytest.raises(FileExistsError):
        locked(*args)


@pytest.mark.parametrize("split,index,date", [
    ("dev", 0, "2026-07-01"), ("held", -1, "2021-06-30")
])
def test_out_of_window_cannot_be_sealed(valid, history, approvals, split, index, date):
    directory = valid[0]
    path = directory / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[index]["as_of"] = date
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / f"{split}.reviews.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in approvals(rows)))
    with pytest.raises(ValueError, match="cutoff"):
        freeze(directory, history)
    assert not (directory / "freeze.json").exists()
