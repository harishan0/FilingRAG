"""Cross-encoder reranking with BGE reranker."""

from __future__ import annotations

from typing import TYPE_CHECKING

from filingrag.config import RERANK_TOP_N, RERANKER_MODEL
from filingrag.schemas import ScoredChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class Reranker:
    """Rerank candidate chunks with a cross-encoder."""

    def __init__(self, model_name: str = RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_n: int = RERANK_TOP_N,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self.model.predict(pairs)
        reranked = [
            ScoredChunk(chunk=c.chunk, score=float(s), source="rerank")
            for c, s in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:top_n]
