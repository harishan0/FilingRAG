"""Grounded answer generation with inline citations."""

from __future__ import annotations

import json
import re

from filingrag.config import LLM_MODEL, OPENAI_API_KEY
from filingrag.schemas import Citation, ChunkRecord, PipelineResult, ScoredChunk

_CITATION_PATTERN = re.compile(r"\[[^\]]+\|[^\]]+\|[^\]]+\|[^\]]+\]")


def _unwrap_chunks(chunks: list[ChunkRecord] | list[ScoredChunk]) -> list[ChunkRecord]:
    """Normalize ChunkRecord or ScoredChunk inputs to ChunkRecord list."""
    if not chunks:
        return []
    if isinstance(chunks[0], ScoredChunk):
        return [item.chunk for item in chunks]  # type: ignore[misc]
    return list(chunks)  # type: ignore[arg-type]


def _format_context(chunks: list[ChunkRecord]) -> str:
    parts = []
    for i, chunk in enumerate(chunks):
        parts.append(
            f"CHUNK {i} id={chunk.chunk_id} {chunk.citation_label()}\n{chunk.text}"
        )
    return "\n\n".join(parts)


def _build_citations(answer: str, chunks: list[ChunkRecord], used_ids: set[str]) -> tuple[list[ChunkRecord], list[Citation]]:
    used = [c for c in chunks if c.chunk_id in used_ids] or chunks[:5]
    citations = [
        Citation(chunk_id=c.chunk_id, label=c.citation_label(), quote_span=c.text[:160])
        for c in used
    ]
    for match in _CITATION_PATTERN.finditer(answer):
        label = match.group(0)
        if any(c.label == label for c in citations):
            continue
        chunk = next((c for c in chunks if c.citation_label() == label), None)
        if chunk is not None:
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    label=label,
                    quote_span=chunk.text[:160],
                )
            )
    return used, citations


def generate_answer(
    question: str,
    chunks: list[ChunkRecord] | list[ScoredChunk],
    pipeline: str = "full",
) -> PipelineResult:
    """Generate a grounded answer from retrieved chunks with inline citations."""
    records = _unwrap_chunks(chunks)
    if not records:
        return PipelineResult(
            question=question,
            answer="Insufficient evidence in the corpus to answer this question.",
            citations=[],
            chunks_used=[],
            pipeline=pipeline,
        )

    context = _format_context(records)

    if not OPENAI_API_KEY:
        snippets = []
        citations = []
        for chunk in records[:5]:
            snippets.append(f"{chunk.citation_label()} {chunk.text[:240]}...")
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    label=chunk.citation_label(),
                    quote_span=chunk.text[:120],
                )
            )
        answer = "\n".join(f"{c.citation_label()} {c.text[:400]}" for c in records[:5])
        return PipelineResult(
            question=question,
            answer=answer,
            citations=citations,
            chunks_used=records[:5],
            pipeline=pipeline,
        )

    try:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = f"""Answer the question using ONLY the provided chunks from SEC filings and earnings calls.

Rules:
- Answer only from the chunks below; do not use outside knowledge.
- Cite sources inline using this format: [TICKER | doc_type | fiscal_period | section]
- If the chunks do not contain enough evidence, say so explicitly.

Return JSON: {{"answer": "...", "citation_chunk_ids": ["..."]}}

Question: {question}

Context:
{context}
"""
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content or "{}")
        answer = data.get("answer") or "Insufficient evidence in the corpus to answer this question."
        used_ids = set(data.get("citation_chunk_ids") or [])
        used, citations = _build_citations(answer, records, used_ids)
        return PipelineResult(
            question=question,
            answer=answer,
            citations=citations,
            chunks_used=used,
            pipeline=pipeline,
        )
    except Exception as exc:
        return PipelineResult(
            question=question,
            answer=f"Generation error: {exc}",
            citations=[],
            chunks_used=records[:3],
            pipeline=pipeline,
        )
