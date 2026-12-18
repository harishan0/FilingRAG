import importlib.util
import json
from pathlib import Path

from filingrag.phase_a.contracts import Filing


def command():
    spec = importlib.util.spec_from_file_location("phase_a", Path(__file__).parents[1] / "scripts/phase_a.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_release_gate(tmp_path, monkeypatch):
    cli = command()
    monkeypatch.setattr(cli, "verify_release", lambda root: {"manifest": "xyz"})
    summary = dict(reviewed=60, future_leaks=0, uncited_numbers=0, invalid_sources=0, replay_matches=True,
                   retrieval_measured=True, lookup_measured=True, unverified_mappings=0,
                   demos_passed=True, status="final", manifest="xyz")
    # Passing self-reported flags alone must never admit an unverified release.
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    assert cli.check_release(tmp_path, summary)
    monkeypatch.setattr(cli, "_audit_release", lambda root, summary: [])
    assert cli.check_release(tmp_path, summary) == []
    for key, value in [("reviewed", 59), ("invalid_sources", 1), ("future_leaks", 1), ("uncited_numbers", 1),
                       ("replay_matches", False), ("retrieval_measured", False), ("status", "pilot"),
                       ("manifest","other"), ("lookup_measured", False), ("unverified_mappings", 1)]:
        assert cli.check_release(tmp_path, {**summary, key: value})
    assert cli.check_release(tmp_path, {})


def test_nested(tmp_path, monkeypatch):
    from filingrag.phase_a import archive
    from filingrag.ingestion import snapshot
    history = tmp_path / "history"
    small = tmp_path / "small"
    for name in ("originals", "text", "companyfacts"):
        (history / name).mkdir(parents=True)
    rows = []
    for i, date in enumerate(("2024-06-30", "2024-07-01")):
        a = f"a{i}"
        rows.append(Filing("0000000001", "X", a, "10-Q", "https://example.org", date,
                           "2024-05-31", 2024, "Q1", "abc"))
        (history / "text" / f"{a}.txt").write_text(a)
        (history / "originals" / f"{a}.html").write_text(a)
    (history / "companyfacts/0000000001.json").write_text("broken")
    (history / "facts.jsonl").write_text('{}\n{"accession":"a0"}\n{"accession":"a1"}\n')
    pin = {"originals": {"a0":"h0", "a1":"h1"}, "reviews":{"a0":[],"a1":[]}}
    monkeypatch.setattr(archive, "verify_release", lambda root: {})
    monkeypatch.setattr(snapshot, "export_manifest", lambda root: pin)
    monkeypatch.setattr(snapshot, "load_filings", lambda root: rows)
    monkeypatch.setattr(archive, "seal_release", lambda root, filings: {})
    assert archive.make_subset(history, small) == rows[1:]
    assert [json.loads(line)["accession"] for line in
            (small / "facts.jsonl").read_bytes().splitlines()[1:]] == ["a1"]
    assert not (small / "text/a0.txt").exists()
    assert (small / "text/a1.txt").read_text() == "a1"
    assert list(json.loads((small / "manifest.json").read_bytes())["originals"]) == ["a1"]


def test_noncalendar():
    from filingrag.agents.resolution import resolve
    from filingrag.phase_a.contracts import Request
    q = Request("NVIDIA quarter ended 2026-04-26","2026-06-30","temporal")
    filing = Filing("0001045810","NVDA","example","10-Q","https://example.org",
                    "2026-05-20","2026-04-26",2027,"Q1","abc")
    slot, = resolve(q, [filing]).slots
    assert slot.filing == filing


def test_demo_checks_use_distinct_periods_and_original_accessions():
    from types import SimpleNamespace as Record
    from decimal import Decimal
    cli = command()
    q = Record(fp="Q3", fy=2025, ticker="META", accession="q", filed="2025-10-30")
    y = Record(fp="FY", fy=2025, ticker="META", accession="y", filed="2026-01-29")
    def hit(filing, text):
        return Record(chunk=Record(text=text, accession=filing.accession, filed_date=filing.filed))

    def run(root, req, **kwargs):
        assert kwargs == {"lexical": True}
        if "NVIDIA" in req.question:
            f = Record(ticker="NVDA", fy=2027, fp="Q1", end="2026-04-26")
            return Record(selection=Record(required=[f]))
        if "income" in req.question:
            if "FY2026" in req.question:
                return Record(mode="partial", calculation=Record(value=None))
            return Record(calculation=Record(value=Decimal("1902000000")),
                          citations=[{"accession":"x"}, {"accession":"y"}])
        early = req.as_of == "2025-12-31"
        filings = [q] if early else [q, y]
        hits = [hit(q, "Capital expenditures were $19.37 billion.")]
        if not early:
            hits.append(hit(q if wrong else y, "Capital expenditures were $72.22 billion."))
        return Record(selection=Record(required=filings, ranked=hits, missing=["annual"] if early else []))

    wrong = False
    results = cli.demo_checks(None, run)
    assert set(results) == {"meta", "as_of", "nvda", "income", "missing"}
    assert all(results.values())
    wrong = True
    assert not cli.demo_checks(None, run)["meta"]


def test_diagnostic_gate_requires_exact_reviewed_sources():
    cli = command()
    rows = {"checked": {"X": [["A", "num", "fact:x", "row"]]}, "missing": []}
    assert cli.missing_count(rows, {"fact:x"}) == 0
    assert cli.missing_count(rows, {"fact:y"}) > 0
    assert cli.missing_count(rows, set()) > 0
    assert cli.missing_count(dict(rows, missing=["fact:z"]), {"fact:x"}) > 0
