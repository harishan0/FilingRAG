"""Chunk JSONL persistence and lookup utilities."""

from __future__ import annotations

import json
from pathlib import Path

from filingrag.config import CHUNKS_PATH
from filingrag.schemas import ChunkRecord


def write_chunks(chunks: list[ChunkRecord], path: Path | None = None, *, newline: str | None = None) -> Path:
    """Write chunks to JSONL."""
    out = path or CHUNKS_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline=newline) as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    return out


def read_chunks(path: Path | None = None) -> list[ChunkRecord]:
    """Read all chunks from JSONL."""
    src = path or CHUNKS_PATH
    if not src.exists():
        return []
    chunks: list[ChunkRecord] = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(ChunkRecord.from_dict(json.loads(line)))
    return chunks


def chunk_lookup(chunks: list[ChunkRecord] | None = None) -> dict[str, ChunkRecord]:
    """Build chunk_id -> ChunkRecord map."""
    items = chunks if chunks is not None else read_chunks()
    return {c.chunk_id: c for c in items}
