"""Naive dense-only baseline: top-k, no rewrite/rerank/self-correction."""

from __future__ import annotations

from filingrag.config import BASELINE_TOP_K
from filingrag.generation.answer import generate_answer
from filingrag.indexing.dense_index import DenseIndex
from filingrag.schemas import PipelineResult, ScoredChunk


class BaselinePipeline:
    """Dense retrieval baseline without query rewriting, reranking, or self-correction."""

    def __init__(self, dense: DenseIndex | None = None) -> None:
        self.dense = dense or DenseIndex.load()

    def retrieve(self, question: str) -> list[ScoredChunk]:
        """Return top-k dense hits for smoke tests and debugging."""
        return self.dense.search(question, k=BASELINE_TOP_K)

    def run(self, question: str) -> PipelineResult:
        scored = self.retrieve(question)
        return generate_answer(question, scored, pipeline="baseline")


def run_baseline(question: str) -> PipelineResult:
    """Run the dense-only baseline pipeline end-to-end."""
    return BaselinePipeline().run(question)
