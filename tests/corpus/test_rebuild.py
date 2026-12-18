import json

import httpx
import pytest

from filingrag.ingestion.snapshot import build_snapshot, load_filings, rebuild_snapshot


@pytest.fixture
def archive(tmp_path, mock_sec):
    root = tmp_path / "archive"
    build_snapshot(root, offline=False)
    return root


@pytest.fixture
def changed_primary(archive, transport):
    def handler(request):
        path = request.url.path
        assert not path.startswith("/submissions")
        if path.startswith("/Archives"):
            return httpx.Response(200, content=b"<p>Changed evidence</p>")
        cik = int(path.split("CIK")[1][:10])
        return httpx.Response(200, json={"cik": cik, "facts": {}})

    transport(handler)


@pytest.mark.parametrize("path", [
    "companyfacts/0001045810.json", "submissions/CIK0001045810.json",
    "originals/0001045810-26-000001.html", "text/0001045810-26-000001.txt",
])
def test_corrupt_archive(archive, tmp_path, path):
    (archive / path).write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        rebuild_snapshot(archive / "manifest.json", tmp_path / "out", offline=True)


def test_rebuild(archive, tmp_path, changed_primary):
    pin = archive / "manifest.json"
    before = pin.read_bytes()
    clean, fresh = tmp_path / "clean", tmp_path / "fresh"
    assert rebuild_snapshot(pin, clean, offline=True) == load_filings(archive)
    assert (clean / "manifest.json").read_bytes() == before
    assert (clean / "cache.json").read_bytes() == (archive / "cache.json").read_bytes()
    with pytest.raises(ValueError, match="drift"):
        rebuild_snapshot(pin, fresh, offline=False)
    drift = json.loads((fresh / "drift.json").read_bytes())
    assert "0001045810-26-000001" in drift["accessions"]
    assert pin.read_bytes() == before
    assert not (fresh / "manifest.json").exists()


@pytest.mark.parametrize("filename", ["public.json", "manifest.json"])
def test_standalone_pin(archive, tmp_path, mock_sec, filename):
    pin = tmp_path / filename
    pin.write_bytes((archive / "manifest.json").read_bytes())
    fresh = tmp_path / "fresh"
    mock_sec.requests.clear()
    assert rebuild_snapshot(pin, fresh, offline=False) == load_filings(archive)
    assert len(mock_sec.requests) == 10
    assert all("submissions" not in path for path in mock_sec.requests)
    assert (fresh / "manifest.json").read_bytes() == pin.read_bytes()


def test_parser_drift(archive, tmp_path, monkeypatch):
    monkeypatch.setattr("filingrag.ingestion.snapshot.PARSER", "changed-parser")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="drift"):
        rebuild_snapshot(archive / "manifest.json", out, offline=True)
    assert json.loads((out / "drift.json").read_bytes())["parser"]["actual"] == "changed-parser"
    assert not (out / "manifest.json").exists()


def test_preserve_source(archive, mock_sec, tmp_path):
    pin = archive / "manifest.json"
    mock_sec.requests.clear()
    with pytest.raises((FileExistsError, ValueError)):
        rebuild_snapshot(pin, archive, offline=False)
    altered = json.loads(pin.read_bytes())
    altered["filings"][0]["url"] = altered["filings"][0]["url"].replace("/1045810/", "/123/")
    public = tmp_path / "pin.json"
    public.write_bytes(json.dumps(altered).encode())
    with pytest.raises(ValueError, match="URL"):
        rebuild_snapshot(public, tmp_path / "fresh", offline=False)
    assert not mock_sec.requests
