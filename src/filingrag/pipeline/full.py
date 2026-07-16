"""Full agentic RAG pipeline: route -> decompose -> hybrid+rerank -> sufficiency -> generate."""

from __future__ import annotations

import re

from filingrag.agents.rewriter import decompose_query
from filingrag.agents.router import KNOWN_TICKERS, route_query
from filingrag.agents.sufficiency import check_sufficiency
from filingrag.config import MAX_RETRIES, RERANK_TOP_N
from filingrag.generation.answer import generate_answer
from filingrag.retrieval.hybrid import HybridRetriever
from filingrag.schemas import PipelineResult, RetrievalFilters, ScoredChunk


class FullPipeline:
    """End-to-end agentic RAG over filings and earnings transcripts."""

    def __init__(self, retriever: HybridRetriever | None = None) -> None:
        self.retriever = retriever or HybridRetriever()

    def _merge_chunks(self, lists: list[list[ScoredChunk]]) -> list[ScoredChunk]:
        best: dict[str, ScoredChunk] = {}
        for lst in lists:
            for item in lst:
                cid = item.chunk.chunk_id
                if cid not in best or item.score > best[cid].score:
                    best[cid] = item
        merged = list(best.values())
        merged.sort(key=lambda x: x.score, reverse=True)
        return merged

    def _filters_for_subquery(self, sub_query: str, route_tickers: list[str]) -> RetrievalFilters:
        found = [t for t in KNOWN_TICKERS if re.search(rf"\b{t}\b", sub_query.upper())]
        tickers = found or route_tickers
        return RetrievalFilters(tickers=tickers, doc_types=[])

    def _retrieve_for_queries(
        self, queries: list[str], route_tickers: list[str]
    ) -> list[ScoredChunk]:
        scored_lists: list[list[ScoredChunk]] = []
        for sq in queries:
            filters = self._filters_for_subquery(sq, route_tickers)
            scored_lists.append(
                self.retriever.retrieve(
                    sq, filters=filters, rerank=True, rerank_top_n=RERANK_TOP_N
                )
            )
        return self._merge_chunks(scored_lists)[:RERANK_TOP_N]

    def run(self, question: str) -> PipelineResult:
        route = route_query(question)
        sub_queries = decompose_query(question, route)
        fused = self._retrieve_for_queries(sub_queries, route.tickers)

        retries = 0
        current_query = question
        while retries < MAX_RETRIES:
            grade = check_sufficiency(current_query, fused)
            if grade.status == "sufficient":
                break
            retries += 1
            current_query = grade.reformulated_query or current_query
            print(f"[full] retry {retries}/{MAX_RETRIES}: {current_query}")
            extra = self._retrieve_for_queries([current_query], route.tickers)
            fused = self._merge_chunks([fused, extra])[:RERANK_TOP_N]

        result = generate_answer(question, fused, pipeline="full")
        result.sub_queries = sub_queries
        result.retries = retries
        return result


def run_full(question: str) -> PipelineResult:
    """Run the full agentic pipeline end-to-end."""
    return FullPipeline().run(question)
