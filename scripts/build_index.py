"""Chunk corpus and build BM25 + FAISS indexes."""

from __future__ import annotations

import sys
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from filingrag.config import CHUNKS_PATH, ensure_dirs
from filingrag.indexing import bm25_index, dense_index
from filingrag.indexing.store import write_chunks
from filingrag.processing.chunking import build_chunks_from_corpus

app = typer.Typer(add_completion=False, help="Build FilingRAG chunks and search indexes.")


@app.command()
def main(
    skip_dense: bool = typer.Option(False, "--skip-dense", help="Skip dense/FAISS index (BM25 only)."),
    skip_bm25: bool = typer.Option(False, "--skip-bm25", help="Skip BM25 index."),
    chunks_only: bool = typer.Option(False, "--chunks-only", help="Only write chunks.jsonl."),
) -> None:
    ensure_dirs()
    typer.echo("Chunking corpus...")
    chunks = build_chunks_from_corpus()
    if not chunks:
        typer.echo("No documents found under data/raw. Run scripts/fetch_corpus.py first.")
        raise typer.Exit(code=1)

    out = write_chunks(chunks)
    typer.echo(f"Wrote {len(chunks)} chunks -> {out}")

    if chunks_only:
        return

    if not skip_bm25:
        typer.echo("Building BM25 index...")
        bm25_index.build_and_save(chunks)
        typer.echo("BM25 index saved.")

    if not skip_dense:
        typer.echo("Building dense FAISS index (CPU — may take a while)...")
        dense_index.build_and_save(chunks)
        typer.echo("Dense index saved.")

    typer.echo(f"Done. Chunks at {CHUNKS_PATH}")


if __name__ == "__main__":
    app()
