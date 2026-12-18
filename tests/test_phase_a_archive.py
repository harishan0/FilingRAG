import json
from hashlib import sha256

import pytest

from filingrag.phase_a.contracts import Filing
from filingrag.schemas import ChunkRecord


def test_path_escape():
    from filingrag.phase_a.archive import snapshot_root
    for name in ["../raw", "C:/absolute", "nested/test", "..", ""]:
        with pytest.raises(ValueError):
            snapshot_root(name)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    from filingrag.phase_a import archive as ar
    from filingrag.ingestion import snapshot
    from filingrag.processing import chunking
    from filingrag.facts import service
    original = tmp_path / "history"
    f = Filing("0000000001", "X", "a", "10-K", "https://example.org/k", "2025-01-31",
               "2024-12-31", 2024, "FY", sha256(b"text").hexdigest())

    def build(root, *, offline):
        root.mkdir(parents=True, exist_ok=True)
        (root / "manifest.json").write_text('{"parser":"test-v1"}')
        return [f]

    def facts(root, filings):
        data = b'{"allowlist": "v1"}\n'
        (root / "facts.jsonl").write_bytes(data)
        return sha256(data).hexdigest()

    def chunks(root, filings):
        return [ChunkRecord("a0", "text", "X", "10-K", "FY2024", "Item", f.filed,
                            "text/a.txt", accession=f.accession, start=0, stop=4, digest=f.sha256)]

    monkeypatch.setattr(snapshot, "build_snapshot", build)
    monkeypatch.setattr(snapshot, "rebuild_snapshot", lambda pin, root, offline: build(root, offline=offline))
    monkeypatch.setattr(chunking, "snapshot_chunks", chunks)
    monkeypatch.setattr(service, "build_facts", facts)
    ar.prepare(original, pin=None, offline=False)
    return original


def test_pin_and_replay(archive, tmp_path):
    from filingrag.phase_a.archive import prepare, verify_release
    fresh = tmp_path / "replay"
    release = prepare(fresh, pin=archive / "manifest.json", offline=True)
    assert release == verify_release(archive) == verify_release(fresh)
    with pytest.raises(FileExistsError):
        prepare(fresh, pin=None, offline=True)
    (fresh / "facts.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="drift"):
        verify_release(fresh)


def test_changed_facts(archive, tmp_path):
    from filingrag.phase_a.archive import prepare
    path = archive / "release.json"
    data = json.loads(path.read_bytes())
    data["facts"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="drift"):
        prepare(tmp_path / "fresh", pin=archive / "manifest.json", offline=True)
    assert not (tmp_path / "fresh/ready.json").exists()


def test_pinned_chunk_bytes_ignore_host_newlines(tmp_path):
    from filingrag.indexing.store import write_chunks
    c = ChunkRecord("id", "text", "X", "10-K", "FY2024", "Item", "2025-01-31", "text")
    path = write_chunks([c], tmp_path / "chunks.jsonl", newline="\r\n")
    assert path.read_bytes().endswith(b"\r\n")


def test_reject_damaged_source_before_replay(archive, tmp_path):
    from filingrag.phase_a.archive import prepare
    (archive / "facts.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="drift"):
        prepare(tmp_path / "new", pin=archive / "manifest.json", offline=True)


def test_tampered_sqlite_rejected(tmp_path):
    import sqlite3
    from filingrag.phase_a.archive import check_fact_index
    from filingrag.facts.store import index
    from filingrag.facts.normalize import Fact, record
    from decimal import Decimal
    fact = Fact("0000000001", "a", "net_income", "us-gaap", "NetIncomeLoss", "2024-01-01",
                "2024-12-31", "USD", "10-K", "2025-01-31", "url", "fact:abc", Decimal("125"))
    index(tmp_path, [fact])
    (tmp_path / "facts.jsonl").write_text("{}\n" + json.dumps(record(fact)) + "\n")
    check_fact_index(tmp_path)
    with sqlite3.connect(tmp_path / "facts.sqlite3") as db:
        db.execute("UPDATE facts SET value='1'")
    with pytest.raises(ValueError, match="drift"):
        check_fact_index(tmp_path)
