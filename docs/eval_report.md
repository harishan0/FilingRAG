# Eval report

## Setup

- Corpus: **real SEC filings only** (27 documents; latest 10-K + 2× 10-Q for MU, IREN, NVDA, AVGO, SMCI, META, AMZN, GOOGL, DUOL). See [corpus_coverage.md](corpus_coverage.md).
- Questions: all **30** rows in `eval/questions.jsonl` (ground truths paraphrased from filing text; labels only are tracked in git).
- Pipelines: `baseline` (dense-only top-k) vs `full` (route + decompose + hybrid + rerank + sufficiency).
- Scoring: OpenAI `gpt-4o-mini` as generator + judge (RAGAS-style metrics).
- Generated locally via `python scripts/run_eval.py --limit 30`. Aggregate table below is published for the portfolio narrative; raw `data/eval_results/{baseline,full}.jsonl` stay gitignored because they embed filing excerpts.

## Aggregate metrics

| Metric | Baseline | Full | Delta |
|---|---:|---:|---:|
| faithfulness | 0.7433 | 0.8267 | +0.0834 |
| answer_relevancy | 0.8000 | 0.8933 | +0.0933 |
| context_precision | 0.7400 | 0.7867 | +0.0467 |
| context_recall | 0.7067 | 0.7967 | +0.0900 |

## Interpretation

The full pipeline beats baseline on **all four** metrics. Gains are largest on answer relevancy and context recall, consistent with hybrid retrieval + rerank + decomposition helping multi-ticker and temporal questions that dense-only often under-covers.

An earlier offline **synthetic** smoke run (15 short docs, heuristic stubs, no API key) showed near-parity or slight baseline wins — expected when dense already surfaces every snippet and answers are not LLM-generated. Prefer this real-corpus table for the public narrative.

## How to reproduce

```bash
# .env with OPENAI_API_KEY and SEC_USER_AGENT
python scripts/fetch_corpus.py --skip-transcripts
python scripts/build_index.py
python scripts/run_eval.py --limit 30
```

Compare aggregates in local `data/eval_results/comparison.md` (gitignored). Do not commit eval JSONL contexts.
