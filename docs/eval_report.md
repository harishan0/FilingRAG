# Eval report

## Setup

- Corpus: synthetic demo (`scripts/seed_synthetic_corpus.py`), 15 short docs
- Questions: first 20 rows from `eval/questions.jsonl`
- Pipelines: `baseline` (dense-only top-k) vs `full` (route + decompose + hybrid + rerank + sufficiency)
- Scoring: heuristic fallback inside `filingrag.eval.runner` (no OpenAI key / RAGAS judge on this run)
- Generated: 2026-07-16 via `python scripts/run_eval.py --limit 20`

## Aggregate metrics

| Metric | Baseline | Full | Delta |
|---|---:|---:|---:|
| faithfulness | 1.0000 | 1.0000 | +0.0000 |
| answer_relevancy | 0.3186 | 0.3181 | -0.0005 |
| context_precision | 0.9900 | 0.9875 | -0.0025 |
| context_recall | 0.7225 | 0.6962 | -0.0263 |

## Interpretation

This smoke run does **not** satisfy the PRD success gate (full beating baseline on >=3/4 metrics). That is expected:

1. The synthetic corpus is tiny; dense retrieval already surfaces nearly all relevant snippets.
2. Without an API key, generation is an offline stub, so answer quality does not reflect LLM grounding gains.
3. Heuristic overlap metrics reward longer context lists; baseline returns more chunks (top-5) than full after rerank (top-1..4), which can inflate baseline context_recall.

## How to produce the portfolio table

```bash
# .env with OPENAI_API_KEY
python scripts/fetch_corpus.py
python scripts/build_index.py
python scripts/run_eval.py --limit 30
```

Replace the README table with `data/eval_results/comparison.md` after that run. Prefer RAGAS or the OpenAI judge path over heuristics.