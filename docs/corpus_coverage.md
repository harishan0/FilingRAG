# Corpus coverage

## Strategy

Evaluate on **real SEC filings only** (no synthetic seed docs mixed into the eval index, no scraped transcripts required). Transcript scraping is optional and often noisy; the public quickstart uses `--skip-transcripts`.

**Fetch-only policy:** downloaded EDGAR text under `data/raw/sec/` is **not** committed. Rebuild locally with the commands below.

## Expected corpus shape

- Target: latest **10-K + 2× 10-Q** per ticker via `edgartools`
- Tickers with standard 10-K/10-Q in the documented rebuild: MU, IREN, NVDA, AVGO, SMCI, META, AMZN, GOOGL, DUOL (**27** documents)
- **NBIS**: may have no EDGAR 10-K/10-Q in a given fetch window (foreign issuer / different form set) — excluded from that eval set or marked missing in the manifest
- Transcripts: optional; manual fallback docs live under `data/raw/transcripts/manual/` (README tracked; transcript files gitignored)

Chunk and index counts vary by filing length; rebuild produces `data/processed/` and `data/index/` (gitignored).

## Eval set

`eval/questions.jsonl` has **30** questions with ground truths paraphrased from filing text (capacity, capex, HBM, AI networking, etc.). Labels are tracked; full filing text is not.

## Rebuild commands

```bash
# Clear prior local corpus/index if switching from synthetic → real (or vice versa)
python scripts/fetch_corpus.py --skip-transcripts
python scripts/build_index.py
```

Dry-run planning without overwriting the live manifest:

```bash
python scripts/fetch_corpus.py --skip-transcripts --dry-run
# writes data/processed/manifest.dry_run.json
```

## Mixing corpora

`scripts/seed_synthetic_corpus.py` writes into the same `data/raw/sec/` and `data/raw/transcripts/` trees as the real fetch. **Do not** seed synthetic docs on top of a real corpus (or vice versa) without clearing those directories and rebuilding indexes.
