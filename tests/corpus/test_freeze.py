import json

import pytest

from filingrag.ingestion.sec_edgar import load_tickers
from filingrag.ingestion.snapshot import export_manifest, freeze_legacy, load_filings


@pytest.fixture
def legacy(tmp_path):
    raw, out = tmp_path / "sec", tmp_path / "frozen"
    for row in load_tickers():
        if row["ticker"] == "NBIS":
            continue
        ticker, cik = row["ticker"], row["cik"]
        for index, form in enumerate(("10-K", "10-Q", "10-Q")):
            accession = f"{cik}-25-{index:06d}"
            folder = raw / ticker / form / accession
            folder.mkdir(parents=True)
            meta = dict(
                ticker=ticker, cik=cik, form=form, accession=accession,
                filed_date="2025-05-01", fiscal_period="original", source_url="",
            )
            (folder / "meta.json").write_bytes(json.dumps(meta).encode())
            (folder / "text.txt").write_bytes(b"Annual\r\nreport\r\n")
    seed = raw / "NVDA" / "10-K" / "seed"
    seed.mkdir()
    (seed / "meta.json").write_bytes(b'{"ingest_source":"synthetic_demo"}')
    (seed / "text.txt").write_bytes(b"demo")
    return raw, out


@pytest.fixture
def incomplete(legacy):
    raw, _ = legacy
    for file in (raw / "NVDA/10-K/0001045810-25-000000").iterdir():
        file.unlink()
    return legacy


def test_incomplete_legacy(incomplete):
    with pytest.raises(ValueError, match="27"):
        freeze_legacy(*incomplete)


def test_freeze(legacy):
    raw, out = legacy
    rows = freeze_legacy(raw, out)
    assert len({f.accession for f in rows}) == 27
    assert all((f.end, f.fy, f.fp) == ("", None, None) for f in rows)
    assert rows == load_filings(out)
    pin = export_manifest(out)
    assert len(pin["legacy_periods"]) == 27
    assert pin["legacy_periods"][rows[0].accession] == "original"
    assert rows[0].url.endswith(f"/{rows[0].accession}-index.html")
    assert (out / "manifest.json").read_bytes() == json.dumps(
        pin, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    text = out / "text" / (rows[0].accession + ".txt")
    assert text.read_bytes() == b"Annual\r\nreport\r\n"
    with pytest.raises(FileExistsError):
        freeze_legacy(*legacy)
    text.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        load_filings(out)


def test_wrong_issuer(legacy):
    raw, out = legacy
    meta = raw / "NVDA/10-K/0001045810-25-000000/meta.json"
    meta.write_bytes(meta.read_bytes().replace(b"NVDA", b"META"))
    with pytest.raises(ValueError):
        freeze_legacy(*legacy)
    assert not (out / "manifest.json").exists()


@pytest.mark.parametrize("bad", ["duplicate", "unsafe", "hash", "shape"])
def test_corrupt_manifest(legacy, bad):
    _, out = legacy
    rows = freeze_legacy(*legacy)
    pin = export_manifest(out)
    if bad == "duplicate":
        pin["filings"].append(pin["filings"][0])
    if bad == "unsafe":
        pin["filings"][0]["accession"] = "../seed"
    if bad == "hash":
        (out / "originals" / (rows[0].accession + ".json")).write_bytes(b"{}")
    if bad == "shape":
        del pin["filings"][0]["form"]
    (out / "manifest.json").write_bytes(json.dumps(pin).encode())
    with pytest.raises(ValueError):
        export_manifest(out)
