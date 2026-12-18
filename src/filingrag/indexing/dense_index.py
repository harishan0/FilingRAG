"""Dense vector index backed by FAISS and sentence-transformers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import faiss
import numpy as np

from filingrag.config import (
    CHUNK_ID_MAP_PATH,
    DENSE_K,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    ensure_dirs,
)
from filingrag.indexing.store import read_chunks
from filingrag.schemas import ChunkRecord, RetrievalFilters, ScoredChunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseIndex:
    """FAISS inner-product index over L2-normalized BGE embeddings."""

    def __init__(self, chunks: list[ChunkRecord] | None = None) -> None:
        self._model: SentenceTransformer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._chunk_ids: list[str] = []
        self._chunks: dict[str, ChunkRecord] = {}
        if chunks is not None:
            self.build(chunks)

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        return self._model

    def _embedding_dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _embed_query(self, query: str) -> np.ndarray:
        vectors = self.model.encode(
            [f"{BGE_QUERY_PREFIX}{query}"],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def build(self, chunks: list[ChunkRecord]) -> None:
        """Embed chunks and build an in-memory FAISS index."""
        self._chunk_ids = [chunk.chunk_id for chunk in chunks]
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}

        index = faiss.IndexFlatIP(self._embedding_dim())
        if chunks:
            texts = [chunk.text for chunk in chunks]
            embeddings = self._embed_documents(texts)
            index.add(embeddings)
        self._index = index

    @classmethod
    def from_vectors(cls, chunks: list[ChunkRecord], vectors: np.ndarray, model: SentenceTransformer) -> DenseIndex:
        """Bind a validated matrix in the same row order as the snapshot chunks."""
        instance = cls()
        instance._model = model
        if vectors.shape != (len(chunks), instance._embedding_dim()):
            raise ValueError("Vector shape does not match chunks and model")
        instance._chunk_ids = [c.chunk_id for c in chunks]
        instance._chunks = {c.chunk_id: c for c in chunks}
        instance._index = faiss.IndexFlatIP(instance._embedding_dim())
        instance._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        return instance

    def save(self) -> None:
        """Persist the FAISS index and chunk metadata to disk."""
        ensure_dirs()
        FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        CHUNK_ID_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)

        if self._index is None:
            self._index = faiss.IndexFlatIP(self._embedding_dim())

        faiss.write_index(self._index, str(FAISS_INDEX_PATH))

        payload = {
            "embedding_model": EMBEDDING_MODEL,
            "chunk_ids": self._chunk_ids,
            "chunks": {
                chunk_id: self._chunks[chunk_id].to_dict()
                for chunk_id in self._chunk_ids
                if chunk_id in self._chunks
            },
        }
        with CHUNK_ID_MAP_PATH.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls) -> DenseIndex:
        """Load a persisted index from disk."""
        instance = cls()

        if CHUNK_ID_MAP_PATH.exists():
            with CHUNK_ID_MAP_PATH.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            instance._chunk_ids = list(payload.get("chunk_ids", []))
            chunks_data = payload.get("chunks", {})
            instance._chunks = {
                chunk_id: ChunkRecord.from_dict(chunks_data[chunk_id])
                for chunk_id in instance._chunk_ids
                if chunk_id in chunks_data
            }
        else:
            instance._chunk_ids = []
            instance._chunks = {}

        if FAISS_INDEX_PATH.exists():
            instance._index = faiss.read_index(str(FAISS_INDEX_PATH))
        elif instance._chunk_ids:
            instance._index = faiss.IndexFlatIP(instance._embedding_dim())
        else:
            instance._index = None

        return instance

    def search(
        self,
        query: str,
        k: int = DENSE_K,
        filters: RetrievalFilters | None = None,
    ) -> list[ScoredChunk]:
        """Return top-k chunks by cosine similarity, optionally filtered."""
        if self._index is None or self._index.ntotal == 0:
            return []

        query_vec = self._embed_query(query)
        total = self._index.ntotal
        has_filters = bool(
            filters
            and (filters.tickers or filters.doc_types or filters.fiscal_periods or filters.accessions)
        )
        fetch_k = total if has_filters else min(k, total)

        scores, indices = self._index.search(query_vec, fetch_k)
        results: list[ScoredChunk] = []

        for score, row_idx in zip(scores[0], indices[0], strict=False):
            if row_idx < 0:
                continue
            if row_idx >= len(self._chunk_ids):
                continue

            chunk_id = self._chunk_ids[row_idx]
            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue
            if filters is not None and not filters.matches(chunk):
                continue

            results.append(
                ScoredChunk(chunk=chunk, score=float(score), source="dense")
            )
            if len(results) >= k:
                break

        return results


def build_and_save(chunks: list[ChunkRecord] | None = None) -> DenseIndex:
    """Build a dense index from chunks and persist it."""
    items = read_chunks() if chunks is None else chunks
    index = DenseIndex()
    index.build(items)
    index.save()
    return index
