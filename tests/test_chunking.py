"""Smoke tests for section-aware chunking."""

from __future__ import annotations

from filingrag.processing.chunking import chunk_document, chunk_documents
from filingrag.schemas import DocumentRecord


def _doc(text: str, ticker: str = "NVDA", section: str = "Risk Factors") -> DocumentRecord:
    return DocumentRecord(
        doc_id=f"{ticker}_10-K_FY2025",
        ticker=ticker,
        cik="0000000000",
        doc_type="10-K",
        fiscal_period="FY2025",
        filed_date="2025-01-01",
        section=section,
        source_url="",
        source_path="synthetic.txt",
        text=text,
        ingest_source="synthetic_demo",
    )


def test_chunk_document_short_text_single_chunk() -> None:
    chunks = chunk_document(_doc("NVIDIA faces supply chain risks related to foundries."))
    assert len(chunks) == 1
    assert chunks[0].ticker == "NVDA"
    assert chunks[0].chunk_id.startswith("NVDA_10-K_FY2025_")
    assert "supply chain" in chunks[0].text


def test_chunk_document_long_text_splits_with_overlap() -> None:
    paragraph = "AI demand continues to rise. " * 200
    chunks = chunk_document(_doc(paragraph), chunk_size=64, overlap=16)
    assert len(chunks) > 1
    assert chunks[0].chunk_id.endswith("_0000")
    assert chunks[1].chunk_id.endswith("_0001")


def test_chunk_documents_concatenates() -> None:
    docs = [
        _doc("Micron HBM demand is elevated.", ticker="MU"),
        _doc("IREN reports MW-scale capacity.", ticker="IREN", section="Business"),
    ]
    chunks = chunk_documents(docs)
    assert len(chunks) == 2
    assert {c.ticker for c in chunks} == {"MU", "IREN"}
