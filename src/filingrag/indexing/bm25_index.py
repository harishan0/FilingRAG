"""BM25 sparse retrieval index."""

from __future__ import annotations

from collections.abc import Iterator
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from filingrag.config import BM25_INDEX_PATH, SPARSE_K, ensure_dirs
from filingrag.indexing.store import read_chunks
from filingrag.schemas import ChunkRecord, RetrievalFilters, ScoredChunk


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """BM25 sparse index over chunk text."""

    def __init__(self, chunks: list[ChunkRecord] | None = None) -> None:
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []
        self._chunk_ids: list[str] = []
        self._chunks: dict[str, ChunkRecord] = {}
        if chunks is not None:
            self.build(chunks)

    def build(self, chunks: list[ChunkRecord]) -> None:
        """Tokenize chunks and build a BM25Okapi index."""
        self._chunk_ids = [chunk.chunk_id for chunk in chunks]
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def save(self, path: Path | None = None) -> None:
        """Persist index to a pickle file."""
        ensure_dirs()
        out = path or BM25_INDEX_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenized_corpus": self._tokenized_corpus,
            "chunk_ids": self._chunk_ids,
            "chunks": {
                chunk_id: self._chunks[chunk_id].to_dict()
                for chunk_id in self._chunk_ids
                if chunk_id in self._chunks
            },
        }
        with out.open("wb") as handle:
            pickle.dump(payload, handle)

    @classmethod
    def load(cls, path: Path | None = None) -> BM25Index:
        """Load a persisted index from disk."""
        src = path or BM25_INDEX_PATH
        instance = cls()
        if not src.exists():
            return instance

        with src.open("rb") as handle:
            payload = pickle.load(handle)

        instance._tokenized_corpus = list(payload.get("tokenized_corpus", []))
        instance._chunk_ids = list(payload.get("chunk_ids", []))
        chunks_data = payload.get("chunks", {})
        instance._chunks = {
            chunk_id: ChunkRecord.from_dict(chunks_data[chunk_id])
            for chunk_id in instance._chunk_ids
            if chunk_id in chunks_data
        }

        if instance._tokenized_corpus:
            instance._bm25 = BM25Okapi(instance._tokenized_corpus)
        else:
            instance._bm25 = None

        return instance

    def matching_chunks(self, filters: RetrievalFilters) -> Iterator[ChunkRecord]:
        """Yield only chunks inside the current retrieval scope."""
        return (chunk for chunk in self._chunks.values() if filters.matches(chunk))

    def search(
        self,
        query: str,
        k: int = SPARSE_K,
        filters: RetrievalFilters | None = None,
    ) -> list[ScoredChunk]:
        """Return top-k chunks by BM25 score, optionally filtered."""
        if self._bm25 is None or not self._chunk_ids:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results: list[ScoredChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0:
                continue

            chunk_id = self._chunk_ids[idx]
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            if filters is not None and not filters.matches(chunk):
                continue

            results.append(
                ScoredChunk(chunk=chunk, score=score, source="sparse")
            )
            if len(results) >= k:
                break

        return results


def build_and_save(chunks: list[ChunkRecord] | None = None) -> BM25Index:
    """Build a BM25 index from chunks and persist it."""
    items = read_chunks() if chunks is None else chunks
    index = BM25Index()
    index.build(items)
    index.save()
    return index
