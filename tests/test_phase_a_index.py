import hashlib
import json

import numpy as np
import pytest

from filingrag.indexing.store import write_chunks
from filingrag.schemas import ChunkRecord, RetrievalFilters


class Encoder:
    document_calls = 0

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        if not texts[0].startswith("Represent"):
            self.document_calls += 1
        return np.array([[0.0, 1.0] for _ in texts], dtype=np.float32)


def make_root(root):
    filings, chunks = [], []
    for name, day in [("early", "2025-05-01"), ("later", "2026-02-26")]:
        filings.append(dict(accession=name, filed=day))
        chunks.append(ChunkRecord(name, name, "ZZZ", "10-Q", "Q1", "Income", day,
                                  "file", accession=name, stop=len(name),
                                  digest=hashlib.sha256(name.encode()).hexdigest()))
    (root / "manifest.json").write_text(json.dumps({"filings": filings}))
    write_chunks(chunks, root / "chunks.jsonl")
    return chunks


def test_index_as_of(tmp_path, monkeypatch):
    from filingrag.phase_a import index
    make_root(tmp_path)
    encoder = Encoder()
    monkeypatch.setattr(index, "local_models", lambda: (encoder, object()))
    r = index.open_retriever(tmp_path, "2025-05-01")
    assert [x.accession for x in r.bm25._chunks.values()] == ["early"]
    assert set(r.dense._chunk_ids) == set(r.bm25._chunk_ids)
    assert [x.chunk.accession for x in r.retrieve_dense("profit")] == ["early"]
    index.open_retriever(tmp_path, "2025-05-02")
    assert encoder.document_calls == 1
    assert r.retrieve_dense("profit", filters=RetrievalFilters(accessions=["later"])) == []
    assert not index.open_retriever(tmp_path, "2024-01-01").retrieve_dense("profit")
    both = index.open_retriever(tmp_path, "2026-05-01")
    for a in ("early", "later"):
        assert both.retrieve_dense("profit", filters=RetrievalFilters(accessions=[a]), k=1)[0].chunk.accession == a


def test_revision_drift():
    from filingrag.phase_a.index import cache_key
    assert cache_key("m", "a", "1", "d") != cache_key("m", "b", "1", "d")


@pytest.mark.parametrize("field", ["digest", "filed_date", "accession", "chunk_id"])
def test_reject_corrupt_chunks(tmp_path, field):
    from filingrag.phase_a.index import open_retriever
    rows = make_root(tmp_path)
    setattr(rows[1], field, "early")
    write_chunks(rows, tmp_path / "chunks.jsonl")
    with pytest.raises(ValueError):
        open_retriever(tmp_path, "2026-05-01")


def test_digest_not_timestamp(tmp_path, monkeypatch):
    import os
    from filingrag.phase_a import index
    make_root(tmp_path)
    monkeypatch.setattr(index, "local_models", lambda: (Encoder(), object()))
    index.open_retriever(tmp_path, "2025-05-01")
    path = tmp_path / "chunks.jsonl"
    stamp = path.stat()
    path.write_bytes(path.read_bytes().replace(b'"text": "early"', b'"text": "faked"'))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError):
        index.open_retriever(tmp_path, "2025-05-01")


def test_model_file_pins_have_full_sha256():
    from filingrag.phase_a.index import _HASHES, _MODEL_FILES, REVISIONS
    assert set(_HASHES) == set(REVISIONS)
    for pins in _HASHES.values():
        assert len(pins) == len(_MODEL_FILES)
        assert all(len(bytes.fromhex(h)) == 32 for h in pins)
