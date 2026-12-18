"""Shared types for an isolated experiment. Dates are ISO strings."""

from dataclasses import dataclass
from decimal import Decimal

from filingrag.schemas import ScoredChunk


@dataclass(frozen=True)
class Filing:
    cik: str
    ticker: str
    accession: str
    form: str
    url: str
    filed: str
    end: str
    fy: int | None
    fp: str | None
    sha256: str


@dataclass(frozen=True)
class Request:
    question: str
    as_of: str
    arm: str


@dataclass
class Selection:
    required: list[Filing]
    missing: list[str]
    ranked: list[ScoredChunk]
    events: list[dict]


@dataclass(frozen=True)
class Amount:
    metric: str
    accession: str
    value: Decimal
    unit: str
    source_id: str


@dataclass
class Calculation:
    status: str
    operands: list[Amount]
    value: Decimal | None
    unit: str
    formula: str
    reasons: list[str]


@dataclass
class Run:
    selection: Selection
    answer: str | None
    amounts: list[Amount]
    calculation: Calculation | None
    citations: list[dict]
    mode: str
    reasons: list[str]
    usage: dict[str, int]
