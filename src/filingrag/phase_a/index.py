"""Native BM25 statistics and FAISS vectors over exactly the eligible filings."""

import json
import os
import sqlite3
from datetime import date
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from filingrag.config import EMBEDDING_MODEL, RERANKER_MODEL
from filingrag.indexing.bm25_index import BM25Index
from filingrag.indexing.dense_index import DenseIndex
from filingrag.indexing.store import read_chunks
from filingrag.retrieval.hybrid import HybridRetriever
from filingrag.retrieval.reranker import Reranker

REVISIONS = {
    EMBEDDING_MODEL: "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    RERANKER_MODEL: "2cfc18c9415c912f9d8155881c133215df768a70",
}


def cache_key(model: str, revision: str, preprocessing: str, digest: str) -> str:
    return sha256(json.dumps([model, revision, preprocessing, digest]).encode()).hexdigest()


# Pin bytes as well as directory names. Check once per model load.
_MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json")
_HASHES = {
    EMBEDDING_MODEL: (
        "bc00af31a4a31b74040d73370aa83b62da34c90b75eb77bfa7db039d90abd591",
        "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    RERANKER_MODEL: (
        "289adf7ada1eb6b4afa7589a48a032d45a076cf2e46dcdb3b4cabc33be14f708",
        "ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd",
        "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e"),
}


def _digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def local_models():
    from sentence_transformers import SentenceTransformer

    hub = Path(os.getenv("HF_HUB_CACHE", Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    paths = {}
    for model, rev in REVISIONS.items():
        path = hub / ("models--" + model.replace("/", "--")) / "snapshots" / rev
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing pinned local model {model} at {rev}")
        for filename, expected in zip(_MODEL_FILES, _HASHES[model], strict=True):
            if _digest(path / filename) != expected:
                raise ValueError(f"Model drift: {model} {filename}")
        paths[model] = str(path)
    return (SentenceTransformer(paths[EMBEDDING_MODEL], device="cpu", local_files_only=True),
            Reranker(model_name=paths[RERANKER_MODEL]))


def _vectors(root, chunks, encoder):
    folder = root / "vectors"
    folder.mkdir(exist_ok=True)
    dim = encoder.get_sentence_embedding_dimension()
    vectors = np.empty((len(chunks), dim), dtype=np.float32)
    # Each committed batch can be reused if a long CPU build is interrupted.
    db = sqlite3.connect(folder / "cache.sqlite3")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, data BLOB, hash TEXT)")
        for start in range(0, len(chunks), 64):
            missing = {}
            for i in range(start, min(start + 64, len(chunks))):
                key = cache_key(EMBEDDING_MODEL, REVISIONS[EMBEDDING_MODEL], "normalized-v1", chunks[i].digest)
                row = db.execute("SELECT data, hash FROM vectors WHERE key=?", (key,)).fetchone()
                if row is None:
                    missing[i] = key
                elif len(row[0]) != dim * 4 or sha256(row[0]).hexdigest() != row[1]:
                    raise ValueError("Corrupt cached vector")
                else:
                    vectors[i] = np.frombuffer(row[0], dtype="<f4")
            if not missing:
                continue
            batch = encoder.encode([chunks[i].text for i in missing], normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)
            for (i, key), vec in zip(missing.items(), batch, strict=True):
                if vec.shape != (dim,) or not np.isfinite(vec).all():
                    raise ValueError("Invalid embedding")
                data = np.asarray(vec, dtype="<f4").tobytes()
                db.execute("INSERT OR IGNORE INTO vectors VALUES (?,?,?)", (key, data, sha256(data).hexdigest()))
                vectors[i] = vec
            db.commit()
    finally:
        db.close()
    return vectors


def open_retriever(root: Path, as_of: str) -> HybridRetriever:
    day = date.fromisoformat(as_of)
    if day.isoformat() != as_of:
        raise ValueError("Expected ISO cutoff")
    # Include both file identities, even when callers replace a snapshot at the same path.
    files = (root / "manifest.json", root / "chunks.jsonl")
    stamp = tuple(_digest(p) for p in files)
    return _open(root.resolve(), as_of, stamp, tuple(REVISIONS.items()))


@lru_cache(maxsize=2)
def _open(root, as_of, stamp, revisions):
    rows = json.loads((root / "manifest.json").read_bytes())["filings"]
    dates = {f["accession"]: f["filed"] for f in rows}
    if len(dates) != len(rows):
        raise ValueError("Duplicate accession")
    chunks = []
    seen = set()
    for c in read_chunks(root / "chunks.jsonl"):
        if (not c.accession or dates.get(c.accession) != c.filed_date
                or date.fromisoformat(c.filed_date).isoformat() != c.filed_date
                or c.chunk_id in seen or sha256(c.text.encode()).hexdigest() != c.digest):
            raise ValueError(f"Invalid chunk {c.chunk_id}")
        seen.add(c.chunk_id)
        if c.filed_date <= as_of:
            chunks.append(c)
    if not chunks:
        return HybridRetriever(BM25Index(), DenseIndex(), Reranker())
    encoder, reranker = local_models()
    dense = DenseIndex.from_vectors(chunks, _vectors(root, chunks, encoder), encoder)
    return HybridRetriever(BM25Index(chunks), dense, reranker)
