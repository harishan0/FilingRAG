# FilingRAG

Agentic RAG over SEC filings (and optional earnings transcripts): hybrid search (BM25 + dense), cross-encoder reranking, query decomposition, bounded self-correction, and RAGAS-style evaluation.

**Public corpus policy:** this repo does **not** ship downloaded SEC filings, indexes, or raw eval transcripts. Real data is fetched locally; a synthetic seed script supports offline smoke tests.

## Point-in-time SEC research

The Phase A snapshot covers **165 filings from nine issuers** over five years. Ask for a reported value, compare two fiscal years or reconstruct what had been filed by a date. Inspect the period, source URL, statement concept, formula and ranked evidence in the JSON response.

On the 30-question development set, the offline BM25 pilot retrieved complete evidence for **23/25** answerable questions with period filtering and **11/25** with issuer filtering. Structured lookup answered **19/20** numerical questions exactly. The questions informed development. The full hybrid evaluation and holdout are pending.

With the local `history` snapshot, try these offline queries from the project root.

```bash
python scripts/query.py "Compare META net income FY2024 and FY2025" --snapshot history --pipeline grounded --lexical
python scripts/query.py "Meta Q3 and FY2025 reported capex" --snapshot history --pipeline temporal --as-of 2025-12-31 --lexical --json
python scripts/query.py "NVIDIA quarter ended 2026-04-26" --snapshot history --pipeline temporal --lexical --json
```

The first query prints both values, the absolute difference and the two underlying fact IDs. The second excludes the annual actual until its filing date. The third uses NVIDIA's fiscal quarter.

`--lexical` selects a BM25 preview with statement-row hints. Remove it for pinned dense retrieval, fusion and cross-encoder reranking. Snapshot commands default to offline execution. With `--lexical` removed, the optional `--online` flag allows paid model calls and sends the question and selected filing excerpts to the configured provider. The original commands without a snapshot retain their existing behavior.

See the [Phase A experiment and reproduction guide](docs/phase_a_report.md) for the frozen inputs, benchmark, results and remaining limitations.

The [development labels](eval/phase_a/dev.jsonl) and [aggregate pilot results](docs/phase_a_pilot.json) are public. The held-out prompts, reference answers and review records remain private. Public checkouts can run the development pilot.

## Historical evaluation on 27 filings

Local run on a **27-document real SEC corpus** (9 tickers × latest 10-K + 2× 10-Q) over **30 labeled questions**, scored with OpenAI `gpt-4o-mini` as generator + judge. Aggregate metrics only; raw `data/eval_results/*.jsonl` (which embed filing excerpts) stay local and gitignored.

| Metric | Baseline (dense-only) | Full pipeline | Delta |
|---|---:|---:|---:|
| faithfulness | 0.7433 | 0.8267 | +0.0834 |
| answer_relevancy | 0.8000 | 0.8933 | +0.0933 |
| context_precision | 0.7400 | 0.7867 | +0.0467 |
| context_recall | 0.7067 | 0.7967 | +0.0900 |

Full pipeline beats baseline on all four metrics. Details: [docs/eval_report.md](docs/eval_report.md), [docs/failure_cases.md](docs/failure_cases.md), [docs/corpus_coverage.md](docs/corpus_coverage.md).

## Architecture

```text
User Query
   |
   v
[Router]  -- single-hop / multi-hop / comparison / temporal + ticker hints
   |
   v
[Query Rewriter/Decomposer]  -- rewrite; split multi-hop into sub-queries
   |
   v
[Hybrid Retrieval]  -- BM25 + BGE dense, fused via Reciprocal Rank Fusion
   |
   v
[Cross-Encoder Reranker]  -- bge-reranker-base
   |
   v
[Sufficiency Check]  -- LLM grades context; reformulate + retry (max 2)
   |
   v
[Answer Generation]  -- grounded answer with [TICKER | doc | period | section] citations
   |
   v
[Eval Harness]  -- faithfulness, answer relevancy, context precision/recall vs baseline
```

## Requirements

- Python **3.10+**
- Optional: `OPENAI_API_KEY` for LLM routing, generation, and RAGAS-style judging
- Required for real EDGAR fetch: `SEC_USER_AGENT` with your name + email (SEC policy)
- First index build downloads Hugging Face models (`BAAI/bge-base-en-v1.5`, `BAAI/bge-reranker-base`); expect several hundred MB and a slower first run on CPU

## Quickstart

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -e ".[dev]"

# Windows
copy .env.example .env
# macOS / Linux
# cp .env.example .env
```

Edit `.env`:

- `OPENAI_API_KEY` — needed for full agentic answers and LLM eval (optional for offline retrieval smoke)
- `SEC_USER_AGENT` — e.g. `FilingRAG your-email@example.com` (required for EDGAR)

Keep credentials in the local environment or ignored `.env` file. The SEC downloader sends the identity you configure to the SEC. Generate legacy indexes locally. Only load pickle and FAISS artifacts from a trusted source.

### Option A — offline synthetic demo (no API key, no SEC)

```bash
python scripts/seed_synthetic_corpus.py
python scripts/build_index.py
python scripts/query.py "What was IREN's total power capacity?" --pipeline baseline
python -m pytest
```

### Option B — real SEC corpus (recommended for portfolio eval)

Do **not** mix synthetic and real documents in the same `data/` tree. Clear prior corpus/index if switching:

```bash
# Optional: remove previous local data (Windows PowerShell example)
# Remove-Item -Recurse -Force data\raw\sec, data\processed, data\index -ErrorAction SilentlyContinue

python scripts/fetch_corpus.py --skip-transcripts
python scripts/build_index.py
python scripts/query.py "What was IREN's total power capacity in their latest 10-Q?" --pipeline full
python scripts/run_eval.py --limit 30
```

Transcript scraping (Motley Fool / Seeking Alpha) is optional and often brittle; prefer `--skip-transcripts` or drop files under `data/raw/transcripts/manual/` (see that folder’s README).

## Design decisions

| Decision | Choice | Why |
|---|---|---|
| Vector store | FAISS-CPU + pickle BM25 | Zero infra, laptop-friendly, reproducible |
| Fusion | RRF (k=60) | Robust without score calibration |
| Embeddings | `BAAI/bge-base-en-v1.5` | Strong open baseline on CPU |
| Reranker | `BAAI/bge-reranker-base` | Largest quality lift over naive RAG |
| LLM | `gpt-4o-mini` | Cost-bounded routing, sufficiency, generation, eval judge |
| Chunking | Section-aware + 512/64 overlap fallback | Filings have natural sections; better citations |
| Eval | RAGAS-style + hand labels | Quantitative proof full > baseline |

## Corpus

Tickers in [config/tickers.yaml](config/tickers.yaml): **MU, IREN, NBIS, NVDA, AVGO, SMCI, META, AMZN, GOOGL, DUOL**.

- SEC: latest 10-K + 2× 10-Q via `edgartools` (fetched locally, not committed)
- NBIS: may lack standard 10-K/10-Q on EDGAR for a given fetch window — see [docs/corpus_coverage.md](docs/corpus_coverage.md)
- Transcripts: optional Motley Fool → Seeking Alpha → IR/manual fallback

## What is (and is not) in git

| Tracked | Gitignored (regenerate locally) |
|---|---|
| Source, scripts, config, docs | `.env`, local secrets and private keys |
| Development labels, metadata pins and aggregate reports | Held-out labels, local traces and review artifacts |
| `eval/questions.jsonl` (labels only) | `data/raw/sec/**` (EDGAR text) |
| `data/raw/transcripts/manual/README.md` | Indexes, chunks, eval JSONL/CSV under `data/` |
| Synthetic seed script | Model / HF caches |

## Cost note

Expect single-digit USD for a full 20–30 question RAGAS run on `gpt-4o-mini` (routing + sufficiency + generation + judge). Retrieval/reranking run on CPU.

## Repo map

- `src/filingrag/ingestion/` — SEC + transcripts
- `src/filingrag/processing/` — chunking
- `src/filingrag/indexing/` — BM25, FAISS, chunk store
- `src/filingrag/retrieval/` — RRF, hybrid, reranker
- `src/filingrag/agents/` — router, rewriter, sufficiency
- `src/filingrag/pipeline/` — baseline + full
- `eval/questions.jsonl` — labeled questions
- `scripts/` — fetch, seed, index, query, eval CLIs
- `tests/` — offline unit smoke tests

## License

MIT — see [LICENSE](LICENSE).
