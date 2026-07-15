"""Section-aware chunking with fixed-size overlap fallback."""

from __future__ import annotations

from filingrag.config import CHARS_PER_TOKEN, CHUNK_OVERLAP, CHUNK_SIZE
from filingrag.ingestion.parsers import slugify
from filingrag.schemas import ChunkRecord, DocumentRecord


def _char_budget(tokens: int) -> int:
    return tokens * CHARS_PER_TOKEN


def _split_with_overlap(text: str, size_chars: int, overlap_chars: int) -> list[str]:
    """Recursive character split with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size_chars, len(text))
        if end < len(text):
            # Prefer breaking on paragraph/sentence boundaries
            window = text[start:end]
            break_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if break_at > size_chars // 3:
                end = start + break_at + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(0, end - overlap_chars)
    return chunks


def chunk_document(doc: DocumentRecord, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[ChunkRecord]:
    """Chunk one DocumentRecord into ChunkRecords with stable IDs."""
    size_chars = _char_budget(chunk_size)
    overlap_chars = _char_budget(overlap)
    pieces = _split_with_overlap(doc.text, size_chars, overlap_chars)
    section_slug = slugify(doc.section)
    records: list[ChunkRecord] = []
    for i, piece in enumerate(pieces):
        chunk_id = f"{doc.ticker}_{doc.doc_type}_{doc.fiscal_period}_{section_slug}_{i:04d}"
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                text=piece,
                ticker=doc.ticker,
                doc_type=doc.doc_type,
                fiscal_period=doc.fiscal_period,
                section=doc.section,
                filed_date=doc.filed_date,
                source_path=doc.source_path,
                doc_id=doc.doc_id,
            )
        )
    return records


def chunk_documents(docs: list[DocumentRecord]) -> list[ChunkRecord]:
    """Chunk a list of documents."""
    chunks: list[ChunkRecord] = []
    for doc in docs:
        chunks.extend(chunk_document(doc))
    return chunks


def build_chunks_from_corpus() -> list[ChunkRecord]:
    """Load SEC + transcript DocumentRecords and chunk them."""
    from filingrag.ingestion import sec_edgar, transcripts

    docs = sec_edgar.load_document_records() + transcripts.load_document_records()
    return chunk_documents(docs)
