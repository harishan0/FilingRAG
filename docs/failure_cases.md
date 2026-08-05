# Failure case analysis

Qualitative examples from the **real SEC corpus** eval (30 questions). Aggregate wins for the full pipeline are in [eval_report.md](eval_report.md).

## 1. Single-hop factual: both pipelines often retrieve, full cites tighter

**Example theme (IREN capacity):** questions about Childress MW / hashrate from the latest 10-Q.

- **Baseline:** dense-only usually finds the right filing chunk among top-k, but may return more off-section neighbors.
- **Full:** BM25 + RRF + cross-encoder rerank often keeps fewer, higher-precision contexts with clearer `[IREN | 10-Q | …]` citations.
- **Takeaway:** on easy single-hop facts, metric lift is modest; the qualitative win is ranking and citation precision.

## 2. Comparison: decomposition covers both tickers

**Example theme (NVDA vs MU supply-chain / AI demand):** dual-ticker 10-K comparison questions.

- **Baseline:** dense search often over-weights one company’s chunks; the answer under-represents the other ticker.
- **Full:** router marks `comparison`; decomposer emits per-ticker sub-queries; merged contexts keep both companies before generation.
- **Takeaway:** this is the clearest agentic win — completeness across entities shows up in answer relevancy and context recall.

## 3. Temporal: multi-period filings need generation + multi-hop retrieval

**Example theme (AMZN cash capex Q1 2025 → Q1 2026; META quarterly vs full-year capex):**

- Both pipelines can retrieve relevant quarterly/annual snippets, but synthesizing a trend needs LLM generation grounded in multiple periods.
- Sufficiency retries help when the first pass misses a second period; without enough context, answers stay partial.
- **Takeaway:** temporal questions remain the hardest failure mode; the pipeline structure supports retries, but sparse period coverage in the corpus still limits quality.

## Mitigation checklist

1. Keep questions drafted from filings (`eval/questions.jsonl`) before pipeline runs.
2. Prefer SEC-only corpus (`--skip-transcripts`) for reproducible eval; avoid mixing synthetic seed docs into the same `data/` tree.
3. Publish **aggregate** metrics only; leave raw eval JSONL local (filing excerpts).
