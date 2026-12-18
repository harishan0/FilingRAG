import json
import sys
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from filingrag.eval.experiment import claim, locked, matched, pilot, saved, trial
from filingrag.eval.labels import digest
from filingrag.indexing.store import read_chunks
from filingrag.phase_a.contracts import Amount, Calculation, Run, Selection
from filingrag.schemas import ScoredChunk


@pytest.fixture
def fake():
    def run(root, request, *, oracle=None, online=False, lexical=False, allow_retries=True):
        run.calls.append((request, oracle, online, lexical, allow_retries))
        chunks = [ScoredChunk(c, 1.0) for c in read_chunks(root / "chunks.jsonl")]
        return Run(Selection([], [], chunks, []), None, [], None, [], "excerpts", [], {})
    run.calls = []
    return run


def test_matched(history, pair, fake):
    rows = trial(history, pair, fake)
    assert [r["arm"] for r in rows] == ["baseline", "full", "temporal", "grounded", "oracle"]
    assert {r["as_of"] for r in rows} == {pair["as_of"]}
    assert [c[1] for c in fake.calls] == [None]*4 + [["META-2025", "META-2023"]]
    assert all(r["generated_exact"] is None and r["coverage"] == 1 for r in rows)
    assert rows[3]["lookup_exact"] == rows[3]["structured"] == 0


def test_no_coverage_gain(pair, single, history, small):
    assert matched([pair, single], history, small) == [single["id"]]
    path = small / "manifest.json"
    data = json.loads(path.read_bytes())
    data["filings"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        matched([single], history, small)


def test_interrupted(tmp_path):
    lock = tmp_path / "opened"
    claim(lock)
    with pytest.raises(FileExistsError):
        claim(lock)


def test_temporal_drift(history, pair, fake):
    def drift(root, request, **kwargs):
        r = fake(root, request, **kwargs)
        if request.arm == "grounded":
            r.selection.ranked.pop()
        return r
    with pytest.raises(ValueError, match="retrieval"):
        trial(history, pair, drift)


def test_audit_future_and_unverified(history, pair, fake):
    def bad(root, request, **kwargs):
        r = fake(root, request, **kwargs)
        r.selection.ranked = []
        r.selection.events = [dict(stage="dense", hits=[["a", 1]])]
        return replace(r, mode="generated", answer="wrong",
                       amounts=[Amount("net_income", "META-2023", Decimal(0), "USD", "unknown")])
    old = pair | dict(as_of="2025-01-01", kind="impossible", answerable=False,
                      amounts=[], groups=[], rubric="unavailable", operation=None, result=None)
    rows = trial(history, old, bad, online=True)
    assert len(rows) == 4
    assert all(r["future_leaks"] == 1 and r["uncited_numbers"] == 1 for r in rows)


def test_quote_is_verified_in_ranked_chunk(history, single, fake):
    def text(root, request, **kwargs):
        r = fake(root, request, **kwargs)
        cite = dict(source_id="a@20-27", start=20, stop=27, quote="1235000",
                    accession="META-2025", section="Statement", url="https://example.org/META-2025",
                    metric="net_income", value="1235000", unit="USD")
        if request.arm == "full":
            cite["quote"] = "wrong"
        if request.arm == "baseline":
            cite["value"] = "1235001"
        if request.arm == "temporal":
            cite["unit"] = "EUR"
        if kwargs["oracle"]:
            cite["metric"] = "revenue"
        amount = Amount("net_income", "META-2025", Decimal(1235000), "USD", cite["source_id"])
        return replace(r, mode="generated", answer="1235000", amounts=[amount], citations=[cite])
    rows = trial(history, single, text, online=True)
    assert [r["uncited_numbers"] for r in rows] == [1, 1, 1, 0, 1]
    assert rows[3]["fallback"] == 1 and rows[3]["structured"] == 0
    assert rows[4]["generated_exact"] is None


@pytest.fixture
def structured(fake, monkeypatch):
    amount = Amount("net_income", "META-2025", Decimal(1235000), "USD", "fact:1")
    url = "https://example.org/META-2025"
    cite = dict(source_id="fact:1", accession=amount.accession, url=url, concept="NetIncomeLoss",
                unit="USD", value="1235000", start="2025-01-01", end="2025-12-31")
    fact = SimpleNamespace(**(cite | dict(metric="net_income", value=amount.value,
                                          filed="2026-01-31", form="10-K", cik="0000000099")))
    monkeypatch.setitem(sys.modules, "filingrag.facts.service",
                        SimpleNamespace(provenance=lambda *args: fact))

    def serve(root, request, **kwargs):
        r = fake(root, request, **kwargs)
        if request.arm != "grounded":
            return r
        return replace(r, mode="facts", answer="1235000", amounts=[amount], citations=[cite])

    return serve, amount, fact


@pytest.mark.parametrize("value,unit,formula,uncited", [
    (1235000, "USD", "values", 0),
    (1235001, "USD", "values", 1),
    (1235000, "EUR", "values", 1),
    (1235000, "USD", "difference", 1),
])
def test_single_calculation_audit(history, single, structured, value, unit, formula, uncited):
    serve, amount, _ = structured

    def calculate(root, request, **kwargs):
        r = serve(root, request, **kwargs)
        if request.arm == "grounded":
            r.calculation = Calculation("ok", [amount], Decimal(value), unit, formula, [])
        return r

    row = trial(history, single, calculate)[3]
    assert row["uncited_numbers"] == uncited


def test_structured_provenance(history, single, structured):
    serve, _, fact = structured
    row = trial(history, single, serve)[3]
    assert row["structured"] == row["lookup_exact"] == 1 and row["uncited_numbers"] == 0
    fact.value = Decimal(0)
    row = trial(history, single, serve)[3]
    assert row["structured"] == 0 and row["uncited_numbers"] == 1


@pytest.fixture
def inputs(tmp_path, history, small, dev, approvals):
    directory = tmp_path / "bench"
    directory.mkdir()
    for name, rows in [("dev", dev), ("dev.reviews", approvals(dev))]:
        (directory / f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    from hashlib import sha256
    hashes = {}
    for root in (history, small):
        release = {name: sha256((root / file).read_bytes()).hexdigest()
                   for name, file in [("manifest", "manifest.json"), ("chunks", "chunks.jsonl")]}
        (root / "facts.jsonl").write_bytes(b"")
        release.update(models={"BGE": "revision"}, facts=sha256(b"").hexdigest(), parser="example")
        (root / "release.json").write_text(json.dumps(release))
        hashes[root.name] = digest(release)
    return directory, tmp_path / "out", hashes["history"]


def test_pilot_isolated_and_lexical_explicit(inputs, history, small, fake):
    directory, output, _ = inputs
    target = pilot(directory, output, history, small, fake, {"git_sha": "test"})
    rows, meta = saved(target)
    assert target == output / "pilot"
    assert len(rows) == 145 + 75
    assert not any(call[3] for call in fake.calls)
    assert len(meta["matched"]) == 15
    fake.calls.clear()
    target = pilot(directory, output, history, small, fake, {"git_sha": "test"}, lexical=True)
    rows, meta = saved(target)
    assert target == output / "pilot-lexical"
    assert {row["arm"] for row in rows} == {"full", "temporal", "grounded"}
    assert all(call[3] and not call[2] for call in fake.calls)
    with pytest.raises(ValueError):
        pilot(directory, output, history, small, fake, {}, lexical=True, include_online=True)


def test_preflight_then_lock_before_held_read(inputs, history, small, fake, dev, approvals):
    directory, output, snapshot = inputs
    seal = dict(release="history-v1", reviewed=60, snapshot=snapshot,
                hashes={"dev": digest(dev), "dev.reviews": digest(approvals(dev)),
                        "held": "f"*64, "held.reviews": "a"*64})
    (directory / "freeze.json").write_text(json.dumps(seal))
    target = pilot(directory, output, history, small, fake, {"git_sha": "test"})
    assert target == output / "history-v1"
    with pytest.raises(ValueError):
        locked(directory, output, history, small, fake, {"git_sha": "other"})
    assert not (target / "opened").exists()
    with pytest.raises(FileNotFoundError):
        locked(directory, output, history, small, fake, {"git_sha": "test"})
    assert (target / "opened").exists() and not (target / "held.complete").exists()
    with pytest.raises(FileExistsError):
        locked(directory, output, history, small, fake, {"git_sha": "test"})
    assert saved(target)[1]["reviewed"] == 30


def test_fact_archive_drift_prevents_pilot(inputs, history, small, fake):
    directory, output, _ = inputs
    (history / "facts.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        pilot(directory, output, history, small, fake, {"git_sha": "test"})


def test_controlled_online_generation_has_no_model_retries(history, pair, fake):
    trial(history, pair, fake, online=True)
    assert len([c for c in fake.calls if c[2]]) == 4
    assert all(not c[4] for c in fake.calls if c[2])
