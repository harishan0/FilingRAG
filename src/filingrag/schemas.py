"""Shared data contracts used across the FilingRAG pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

DocType = Literal["10-K", "10-Q", "earnings_call"]
QueryType = Literal["single_hop", "multi_hop", "comparison", "temporal"]
SufficiencyStatus = Literal["sufficient", "insufficient"]


@dataclass
class DocumentRecord:
    """A normalized source document after ingestion."""

    doc_id: str
    ticker: str
    cik: str
    doc_type: DocType
    fiscal_period: str
    filed_date: str
    section: str
    source_url: str
    source_path: str
    text: str
    ingest_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChunkRecord:
    """A text chunk with metadata for retrieval and citation."""

    chunk_id: str
    text: str
    ticker: str
    doc_type: DocType
    fiscal_period: str
    section: str
    filed_date: str
    source_path: str
    doc_id: str = ""
    accession: str = ""
    digest: str = ""
    source_url: str = ""
    start: int = 0
    stop: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkRecord:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def citation_label(self) -> str:
        return f"[{self.ticker} | {self.doc_type} | {self.fiscal_period} | {self.section}]"


@dataclass
class RetrievalFilters:
    """Optional metadata filters applied during retrieval."""

    tickers: list[str] = field(default_factory=list)
    doc_types: list[str] = field(default_factory=list)
    fiscal_periods: list[str] = field(default_factory=list)
    accessions: list[str] = field(default_factory=list)

    def matches(self, chunk: ChunkRecord) -> bool:
        if self.accessions and chunk.accession not in self.accessions:
            return False
        if self.tickers and chunk.ticker not in self.tickers:
            return False
        if self.doc_types and chunk.doc_type not in self.doc_types:
            return False
        if self.fiscal_periods and chunk.fiscal_period not in self.fiscal_periods:
            return False
        return True


@dataclass
class ScoredChunk:
    """A chunk with a relevance score from retrieval or reranking."""

    chunk: ChunkRecord
    score: float
    source: str = ""  # sparse, dense, rrf, rerank

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "source": self.source, **self.chunk.to_dict()}


@dataclass
class RouteResult:
    """Output from the query router."""

    needs_retrieval: bool
    query_type: QueryType
    tickers: list[str] = field(default_factory=list)
    doc_types: list[str] = field(default_factory=list)


@dataclass
class SufficiencyResult:
    """Output from the sufficiency grader."""

    status: SufficiencyStatus
    missing_info: str = ""
    reformulated_query: str = ""


@dataclass
class Citation:
    """An inline citation tied to a source chunk."""

    chunk_id: str
    label: str
    quote_span: str = ""


@dataclass
class PipelineResult:
    """Final pipeline output."""

    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    chunks_used: list[ChunkRecord] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)
    retries: int = 0
    pipeline: str = "full"

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [asdict(c) for c in self.citations],
            "chunks_used": [c.to_dict() for c in self.chunks_used],
            "sub_queries": self.sub_queries,
            "retries": self.retries,
            "pipeline": self.pipeline,
        }


@dataclass
class ManifestEntry:
    """One entry in the corpus manifest."""

    doc_id: str
    ticker: str
    doc_type: str
    fiscal_period: str
    filed_date: str
    source_path: str
    status: str
    ingest_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalQuestion:
    """A labeled evaluation question."""

    id: str
    question: str
    ground_truth: str
    query_type: QueryType
    tickers: list[str] = field(default_factory=list)
    reference_chunk_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalQuestion:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
