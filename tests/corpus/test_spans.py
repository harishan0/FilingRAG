from dataclasses import replace
from hashlib import sha256

import pytest

from filingrag.ingestion.snapshot import _manifest, _seal
from filingrag.phase_a.contracts import Filing
from filingrag.processing.chunking import snapshot_chunks


def archive(root, text):
    accession = "0001045810-26-000052"
    row = Filing(
        "0001045810", "NVDA", accession, "10-Q",
        "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000052/nvda.htm",
        "2026-05-25", "2026-04-26", 2027, "Q1", sha256(text.encode()).hexdigest(),
    )
    (root / "originals").mkdir()
    (root / "text").mkdir()
    data = f"<pre>{text}</pre>".encode()
    (root / "originals" / f"{accession}.html").write_bytes(data)
    (root / "text" / f"{accession}.txt").write_bytes(text.encode())
    _seal(root, _manifest([row], {accession: sha256(data).hexdigest()}, {accession: []}))
    return row


@pytest.fixture
def long_text(tmp_path):
    return tmp_path, archive(tmp_path, "é" * 2300)


@pytest.fixture
def repeated(tmp_path):
    text = "Résumé 📈\r\n" + "ITEM 1. Business\r\nCafé\r\n" * 2
    return tmp_path, archive(tmp_path, text), text


def test_overlap_offsets(long_text):
    root, f = long_text
    chunks = snapshot_chunks(root, [f])
    assert [(c.start, c.stop) for c in chunks] == [(0, 2048), (1792, 2300)]
    assert chunks == snapshot_chunks(root, [f])


def test_spans(repeated):
    root, f, text = repeated
    chunks = snapshot_chunks(root, [f])
    assert len({c.chunk_id for c in chunks}) == len(chunks) == 3
    assert chunks[1].text.strip() == chunks[2].text.strip()
    assert chunks[1].stop <= chunks[2].start
    assert chunks[1].section == "ITEM 1. Business"
    for ordinal, c in enumerate(chunks):
        assert c.chunk_id == f"v1:{f.accession}:{ordinal}:{c.start}:{c.stop}"
        assert text[c.start:c.stop] == c.text
        assert c.digest == sha256(c.text.encode()).hexdigest()
        assert c.accession == c.doc_id == f.accession
        assert c.source_url == f.url
        assert c.source_path == f"text/{f.accession}.txt"
        assert c.fiscal_period == "Q1-2027"
    with pytest.raises(ValueError, match="duplicate"):
        snapshot_chunks(root, [f, f])


def test_reject_unverified_metadata(long_text):
    root, f = long_text
    with pytest.raises(ValueError, match="manifest"):
        snapshot_chunks(root, [replace(f, fp="Q2")])
