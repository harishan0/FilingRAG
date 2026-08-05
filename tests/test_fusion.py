"""Smoke tests for Reciprocal Rank Fusion."""

from __future__ import annotations

from filingrag.retrieval.fusion import reciprocal_rank_fusion
from filingrag.schemas import ChunkRecord, ScoredChunk


def _scored(chunk_id: str, score: float, source: str = "dense") -> ScoredChunk:
    chunk = ChunkRecord(
        chunk_id=chunk_id,
        text=f"text for {chunk_id}",
        ticker="NVDA",
        doc_type="10-K",
        fiscal_period="FY2025",
        section="MD&A",
        filed_date="2025-01-01",
        source_path="x.txt",
        doc_id="NVDA_10-K_FY2025",
    )
    return ScoredChunk(chunk=chunk, score=score, source=source)


def test_rrf_prefers_items_ranked_high_in_multiple_lists() -> None:
    sparse = [_scored("a", 0.9, "sparse"), _scored("b", 0.8, "sparse"), _scored("c", 0.1, "sparse")]
    dense = [_scored("b", 0.95, "dense"), _scored("a", 0.7, "dense"), _scored("d", 0.2, "dense")]

    fused = reciprocal_rank_fusion([sparse, dense], k=60, top_k=4)
    ids = [s.chunk.chunk_id for s in fused]

    assert ids[0] in {"a", "b"}
    assert "b" in ids
    assert "a" in ids
    assert all(s.source == "rrf" for s in fused)
    assert fused[0].score >= fused[-1].score


def test_rrf_respects_top_k() -> None:
    lists = [[_scored(f"c{i}", 1.0 - i * 0.1) for i in range(5)]]
    fused = reciprocal_rank_fusion(lists, top_k=2)
    assert len(fused) == 2
