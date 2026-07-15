"""Central configuration for paths, models, and pipeline parameters."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project root (repo root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = PROJECT_ROOT / "eval"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"
EVAL_LOGS_DIR = DATA_DIR / "eval_logs"

RAW_SEC_DIR = RAW_DIR / "sec"
RAW_TRANSCRIPTS_DIR = RAW_DIR / "transcripts"
MANUAL_TRANSCRIPTS_DIR = RAW_TRANSCRIPTS_DIR / "manual"

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
TICKERS_CONFIG = PROJECT_ROOT / "config" / "tickers.yaml"
EVAL_QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"

BM25_INDEX_PATH = INDEX_DIR / "bm25.pkl"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
CHUNK_ID_MAP_PATH = INDEX_DIR / "chunk_id_map.json"

# Chunking
CHUNK_SIZE = 512  # tokens (approximate via char heuristic)
CHUNK_OVERLAP = 64
CHARS_PER_TOKEN = 4  # rough heuristic for CPU-only tokenization

# Retrieval
SPARSE_K = 50
DENSE_K = 50
RRF_K = 60
FUSION_TOP_K = 50
RERANK_TOP_N = 10
BASELINE_TOP_K = 10

# Self-correction
MAX_RETRIES = 2

# Models
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = "gpt-4o-mini"

# API / SEC
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "FilingRAG user@example.com")

# Ingestion
SEC_FORMS = ["10-K", "10-Q"]
SEC_10Q_COUNT = 2
TRANSCRIPT_QUARTERS = 4
SEC_REQUEST_DELAY_SEC = 0.2


def ensure_dirs() -> None:
    """Create data directories if they do not exist."""
    for path in (
        RAW_SEC_DIR,
        RAW_TRANSCRIPTS_DIR,
        MANUAL_TRANSCRIPTS_DIR,
        PROCESSED_DIR,
        INDEX_DIR,
        EVAL_RESULTS_DIR,
        EVAL_LOGS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
