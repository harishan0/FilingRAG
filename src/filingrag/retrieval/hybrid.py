"""Hybrid sparse + dense retrieval with RRF fusion."""

from __future__ import annotations

from filingrag.config import DENSE_K, FUSION_TOP_K, RERANK_TOP_N, SPARSE_K
from filingrag.indexing.bm25_index import BM25Index
from filingrag.indexing.dense_index import DenseIndex
from filingrag.retrieval.fusion import reciprocal_rank_fusion
from filingrag.retrieval.reranker import Reranker
from filingrag.schemas import RetrievalFilters, ScoredChunk


class HybridRetriever:
    """BM25 + dense retrieval fused via RRF, optionally reranked."""

    def __init__(
        self,
        bm25: BM25Index | None = None,
        dense: DenseIndex | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.bm25 = bm25 if bm25 is not None else BM25Index.load()
        self.dense = dense if dense is not None else DenseIndex.load()
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        filters: RetrievalFilters | None = None,
        k: int = FUSION_TOP_K,
        sparse_k: int = SPARSE_K,
        dense_k: int = DENSE_K,
        rerank: bool = False,
        rerank_top_n: int = RERANK_TOP_N,
    ) -> list[ScoredChunk]:
        sparse_hits = self.bm25.search(query, k=sparse_k, filters=filters)
        dense_hits = self.dense.search(query, k=dense_k, filters=filters)
        fused = reciprocal_rank_fusion([sparse_hits, dense_hits], top_k=k)
        if rerank:
            if self.reranker is None:
                self.reranker = Reranker()
            return self.reranker.rerank(query, fused, top_n=rerank_top_n)
        return fused

    def retrieve_sparse(
        self, query: str, k: int = SPARSE_K, filters: RetrievalFilters | None = None
    ) -> list[ScoredChunk]:
        return self.bm25.search(query, k=k, filters=filters)

    def retrieve_dense(
        self, query: str, k: int = DENSE_K, filters: RetrievalFilters | None = None
    ) -> list[ScoredChunk]:
        return self.dense.search(query, k=k, filters=filters)
