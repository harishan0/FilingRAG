"""Reciprocal Rank Fusion for combining ranked retrieval lists."""

from __future__ import annotations

from filingrag.config import FUSION_TOP_K, RRF_K
from filingrag.schemas import ScoredChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]],
    k: int = RRF_K,
    top_k: int = FUSION_TOP_K,
) -> list[ScoredChunk]:
    """Fuse multiple ranked lists via RRF: score = sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}

    for ranked in ranked_lists:
        for rank, scored in enumerate(ranked, start=1):
            cid = scored.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            # Keep first-seen chunk payload; score updated below
            if cid not in chunks:
                chunks[cid] = scored

    fused = [
        ScoredChunk(chunk=chunks[cid].chunk, score=score, source="rrf")
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused[:top_k]
