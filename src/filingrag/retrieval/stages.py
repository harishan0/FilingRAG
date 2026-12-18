"""Bounded, traceable ranking for one fixed set of eligible filings."""

from __future__ import annotations

from math import isfinite

from filingrag.config import BASELINE_TOP_K, DENSE_K, FUSION_TOP_K, RERANK_TOP_N, RRF_K, SPARSE_K
from filingrag.phase_a.contracts import Filing
from filingrag.retrieval.fusion import reciprocal_rank_fusion
from filingrag.retrieval.hybrid import HybridRetriever
from filingrag.schemas import RetrievalFilters, ScoredChunk


def hit_pairs(hits: list[ScoredChunk]) -> list[list]:
    return [[hit.chunk.chunk_id, float(hit.score)] for hit in hits]


def rank_pass(
    query: str, scope: list[Filing], retriever: HybridRetriever, *,
    dense_only: bool, attempt: int, slot: int, events: list[dict],
) -> list[ScoredChunk]:
    if not scope:
        return []  # Empty RetrievalFilters.accessions would mean unrestricted.
    if not dense_only and retriever.reranker is None:
        raise ValueError("a pinned reranker is required for hybrid search")
    allowed = {f.accession: f for f in scope}
    filters = RetrievalFilters(accessions=list(allowed))

    def record(stage: str, hits: list[ScoredChunk]) -> list[ScoredChunk]:
        for hit in hits:
            chunk = hit.chunk
            row = allowed.get(chunk.accession)
            if row is None or (chunk.filed_date, chunk.ticker, chunk.doc_type) != (
                row.filed, row.ticker, row.form
            ):
                raise ValueError(f"{stage} returned a chunk outside the filing scope")
            if not isfinite(hit.score):
                raise ValueError(f"{stage} returned a non-finite score")
        events.append({
            "stage": stage, "slot": slot, "attempt": attempt, "query": query,
            "accessions": list(allowed), "hits": hit_pairs(hits),
        })
        return hits

    if dense_only:
        return record("dense", retriever.retrieve_dense(query, k=BASELINE_TOP_K, filters=filters))

    sparse = record("sparse", retriever.retrieve_sparse(query, k=SPARSE_K, filters=filters))
    dense = record("dense", retriever.retrieve_dense(query, k=DENSE_K, filters=filters))
    fused = reciprocal_rank_fusion([sparse, dense], k=RRF_K, top_k=FUSION_TOP_K)
    record("rrf", fused)
    return record("rerank", retriever.reranker.rerank(query, fused, top_n=RERANK_TOP_N))
