import json
from dataclasses import replace

import pytest

from filingrag.ingestion.snapshot import _coverage, build_snapshot, export_manifest


def test_isolation(tmp_path, mock_sec):
    rows = build_snapshot(tmp_path, offline=False)
    assert len(rows) == 1
    assert len(list((tmp_path / "companyfacts").glob("*.json"))) == 9
    (tmp_path / "text/seed.txt").write_text("demo")
    assert build_snapshot(tmp_path, offline=True) == rows
    assert build_snapshot(tmp_path, offline=False) == rows
    assert len(mock_sec.requests) == 19
    pin = export_manifest(tmp_path)
    assert pin["coverage"]["IREN"]["10-K"]["gaps"]
    assert pin["coverage"]["NVDA"]["10-Q"]["count"] == 1
    assert pin["legacy_periods"] == {}
    assert rows[0].fy == 2027 and rows[0].fp == "Q1"


@pytest.mark.parametrize("incident", ["404", "503", "link", "fact"])
def test_incomplete(tmp_path, broken_sec, incident):
    broken_sec(incident)
    with pytest.raises(ValueError):
        build_snapshot(tmp_path, offline=False)
    errors = json.loads((tmp_path / "issues.json").read_bytes())
    error, = errors["missing" if incident in {"404", "link"} else "failed"]
    assert error["ticker"] == "NVDA" and error["stage"] and error["reason"]
    if incident != "fact":
        assert error["accession"] == "0001045810-26-000001"
    assert not (tmp_path / "manifest.json").exists()


def test_resume_snapshot(tmp_path, mock_sec, monkeypatch):
    mock_sec.incident = "retry"
    with pytest.raises(ValueError):
        build_snapshot(tmp_path, offline=False)
    mock_sec.requests.clear()
    mock_sec.incident = None

    def unexpected_parse(*args):
        pytest.fail("verified parse must be reused")

    monkeypatch.setattr("filingrag.ingestion.snapshot.parse_filing", unexpected_parse)
    assert len(build_snapshot(tmp_path, offline=False)) == 1
    assert mock_sec.requests == ["/api/xbrl/companyfacts/CIK0001045810.json"]


def test_resume_corrupt(tmp_path, mock_sec):
    mock_sec.incident = "retry"
    with pytest.raises(ValueError):
        build_snapshot(tmp_path, offline=False)
    mock_sec.incident = None
    (tmp_path / "originals/0001045810-26-000001.html").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        build_snapshot(tmp_path, offline=False)
    assert "digest" in (tmp_path / "issues.json").read_text()
    assert not (tmp_path / "manifest.json").exists()


def test_coverage(tmp_path, mock_sec):
    row, = build_snapshot(tmp_path, offline=False)
    prior = replace(row, fp="Q3", fy=2025, filed="2024-12-01")
    gaps = " ".join(_coverage([prior, row])["NVDA"]["10-Q"]["gaps"])
    assert "2025" in gaps and "Q2-2026" in gaps


@pytest.mark.parametrize("incident", ["invalid", "blocked", "fact"])
def test_retry_invalid_response(tmp_path, mock_sec, incident):
    mock_sec.incident = incident
    with pytest.raises(ValueError):
        build_snapshot(tmp_path, offline=False)
    assert not (tmp_path / "manifest.json").exists()
    assert json.loads((tmp_path / "issues.json").read_bytes())["failed"]
    mock_sec.incident = None
    mock_sec.requests.clear()
    rows = build_snapshot(tmp_path, offline=False)
    assert rows[0].fp == "Q1"
    assert len(mock_sec.requests) == 1
