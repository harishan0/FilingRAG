"""Section-aware chunking with fixed-size overlap fallback."""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path

from filingrag.config import CHARS_PER_TOKEN, CHUNK_OVERLAP, CHUNK_SIZE
from filingrag.ingestion.parsers import slugify
from filingrag.ingestion.snapshot import load_filings
from filingrag.phase_a.contracts import Filing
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


_HEADING = re.compile(
    r"^[ \t]*(?:ITEM[ \t]+\d+[A-Z]?\b|PART[ \t]+[IVX]+\b|Risk Factors\b|"
    r"Management['’]?s Discussion\b|MD&A\b|Business Overview\b|Financial Statements\b).*",
    re.IGNORECASE | re.MULTILINE,
)


def _sections(text: str):
    """Yield section titles and boundaries without trimming the source text."""
    headings = [(m.start(), m.group().strip()) for m in _HEADING.finditer(text)]
    if not headings:
        yield "Full Document", 0, len(text)
        return
    if headings[0][0]:
        yield "Preamble", 0, headings[0][0]
    for index, (start, title) in enumerate(headings):
        stop = headings[index + 1][0] if index + 1 < len(headings) else len(text)
        yield title, start, stop


def _label(filing: Filing) -> str:
    if filing.fy is None or filing.fp is None:
        return "unknown"
    if filing.fp == "FY":
        return f"FY{filing.fy}"
    return f"{filing.fp}-{filing.fy}"


def snapshot_chunks(root: Path, filings: list[Filing]) -> list[ChunkRecord]:
    """Slice a verified subset on absolute half-open Unicode character spans."""
    if len({f.accession for f in filings}) != len(filings):
        raise ValueError("duplicate filing accession")
    if not set(filings).issubset(load_filings(root)):
        raise ValueError("requested filing differs from snapshot manifest")

    chunks = []
    ids = set()
    for f in sorted(filings, key=lambda item: item.accession):
        source = f"text/{f.accession}.txt"
        text = (root / source).read_bytes().decode("utf-8")
        for ordinal, (title, start, end) in enumerate(_sections(text)):
            while start < end:
                stop = min(end, start + 2048)
                piece = text[start:stop]
                key = f"v1:{f.accession}:{ordinal}:{start}:{stop}"
                if key in ids:
                    raise ValueError(f"duplicate chunk {key}")
                ids.add(key)
                chunks.append(ChunkRecord(
                    chunk_id=key, text=piece, ticker=f.ticker, doc_type=f.form,
                    fiscal_period=_label(f), section=title, filed_date=f.filed,
                    source_path=source, doc_id=f.accession, accession=f.accession,
                    digest=sha256(piece.encode()).hexdigest(), source_url=f.url,
                    start=start, stop=stop,
                ))
                if stop == end:
                    break
                start = stop - 256
    return chunks
