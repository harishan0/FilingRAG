# Failure case analysis

Examples from the offline synthetic-corpus smoke run (`data/eval_results/{baseline,full}.jsonl`).

## 1. Single-hop: both pipelines retrieve the answer (IREN power)

**Question (q001):** What was IREN's total operating power capacity as of their latest 10-Q?

- **Baseline:** retrieves the IREN 10-Q chunk among top-5 dense hits; stub answer quotes ~510 MW.
- **Full:** same chunk after BM25+RRF+rerank; returns fewer, tighter contexts (2 vs 5) with the citation `[IREN | 10-Q | Q1-2025 | Full Document]`.
- **Takeaway:** on easy single-hop factual queries with a tiny corpus, hybrid/rerank does not change the answer much — it mostly improves ranking/citation precision.

## 2. Comparison: decomposition brings both tickers (NVDA vs MU)

**Question (q009):** How do NVDA and MU characterize AI-driven demand differently in their earnings calls?

- **Baseline:** dense-only often ranks one ticker's earnings snippet highest and under-represents the other in the answer context.
- **Full:** router marks comparison; decomposer emits per-ticker sub-queries (`MU: ...`, `NVDA: ...`); merge keeps both companies' chunks before generation.
- **Takeaway:** this is the core qualitative win of the agentic path. Metric lift will show once answers are LLM-generated and judged for multi-company completeness, not heuristic token overlap.

## 3. Still hard offline: temporal AMZN across quarters

**Question (q016):** How has AMZN's guidance on AWS AI infrastructure investment changed across recent quarters?

- Synthetic corpus has three short AMZN call snippets (Q3-2024, Q4-2024, Q1-2025).
- **Baseline** and **full** both retrieve AMZN snippets, but without an LLM they cannot synthesize a true trend narrative.
- Sufficiency retries do not fire usefully without an API key (heuristic often marks context "sufficient").
- **Takeaway:** temporal reasoning needs real multi-quarter transcripts + LLM generation; the pipeline structure is ready, but offline stubs cannot demonstrate the win.

## Mitigation for the portfolio narrative

1. Draft questions before any pipeline run (done in `eval/questions.jsonl`).
2. Re-run eval with OpenAI + full EDGAR/transcript corpus.
3. Keep these three cases in the README as qualitative evidence even when aggregate tables change.