# FilingRAG Phase A experiment

**Development pilot · December 18, 2026**

Can a retriever find evidence for every requested fiscal period? Can original structured facts support a correct calculation? We measure evidence retrieval before generation and verify the sources used for each operand separately.

## What changed on the development set

The [aggregate results](phase_a_pilot.json) cover 30 development questions on the five-year snapshot and the 15 answerable questions with the same evidence available in both snapshots. The benchmark labels were frozen before tuning. The reported scores use the questions that informed tuning, so they are exploratory.

| Five-year evidence in the top ten | Issuer filter | Period filter and reserved slots | Paired change in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| Single period | 6/10 | 10/10 | +40 [10, 70] |
| Two periods | 0/10 | 8/10 | +80 [50, 100] |
| Narrative | 5/5 | 5/5 | 0 [0, 0] |
| All answerable | 11/25 | 23/25 | +48 [28, 68] |

Both variants use the same query expansion, eligible filings, BM25 scoring, statement-row hints and ten-chunk limit. The control searches eligible reports for the issuer. The temporal variant narrows the search to the original report for each requested period and reserves a result for each. This comparison estimates their combined effect. The candidate pool includes up to 50 BM25 results per requirement plus matching metric rows from eligible statements. Row patterns only rank passages. The structured calculation uses independently qualified facts.

The grounded variant retrieved the same top ten as the temporal variant. It returned **19/20 exact numerical answers** (10/10 single, 9/10 comparison), with qualified facts for all operands in 19/20 cases. No text fallback was available offline. The grounded arm abstained on all five unavailable requests. Across 135 trials, automatic checks found zero future filings, invalid sources or uncited numbers. Independent judgments of answer support and forecast substitutions remain unrun.

On the 15 matched questions, temporal coverage was 15/15 in both snapshots. The issuer control fell from 9/15 to 8/15 as history grew (−6.7 points, 95% interval [−20, 0]). The paired intervals resample questions 10,000 times with seed 42. They do not adjust for development tuning or issuer correlation.

Five-year median / p95 latencies were 819 / 7,011 ms for the control, 467 / 1,064 ms for temporal and 450 / 1,125 ms for grounded. The control ran first and incurred the cost of building indexes. Timing also includes local archive verification. These measurements describe the run order and cannot establish a speed advantage.

### Failure analysis and next experiment

- The initial development run at `d71a1df` found all evidence on 9/25 questions and answered 4/20 numerical requests exactly. Natural wording blocked most structured lookups. A revised parser and statement matching reached 23/25 and 18/20 at `a9a0edc`. Inspection found an excluded quarter had become an extra operand. A new regression test guards this case. These runs share development questions and differ in several ways.
- One comparison required Broadcom FY2025 net income. The original filing contains the answer, but the matching amount in Company Facts uses `ProfitLoss` and a continuing-operations concept. The v1 mapping accepts `NetIncomeLoss`. The tool showed the available operand and withheld the difference. Assess a broader mapping against original statements across issuers before adding it.
- For one missed comparison a required passage was absent from the candidate pool. For the other, all required groups were present before selecting the top ten. Structured lookup still answered both correctly. Phase B should first repeat this analysis on the frozen hybrid pipeline. Only train a reranker if candidate coverage is high and ranking repeatedly discards gold evidence.

### Limits of the run

The pilot at `dc7a89a` used the offline `--lexical` path. In the JSON, `retrieval_measured` and `lookup_measured` refer to the primary hybrid experiment. Both remain false for this supplemental run. No paid generator or judge ran. The full four-arm BGE evaluation and one-time holdout are pending. A smoke test loaded both pinned models, ranked 12 real chunks and returned results from both requested filings. Separate CPU samples took roughly 96 seconds to embed 64 chunks and 24 seconds to rerank ten pairs. At that rate embedding the full history alone would take about 12 hours before cache reuse. Build-time peak memory was not recorded. Measure peak memory and total runtime before expanding to 50 issuers.

## Corpus and validation

The archive covers original 10-K and 10-Q filings submitted from July 1, 2021 through June 30, 2026 inclusive. [SEC submissions and Company Facts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) provide the filing history and entity-wide observations. The accession selects the original report. Inline document metadata determines the fiscal year and quarter. Amendments, foreign forms, guidance and later comparative reprints are excluded from the structured actuals.

| Snapshot | Filings | Chunks | Qualified USD observations |
| --- | ---: | ---: | ---: |
| Five-year history | 165 | 27,925 | 376 |
| Two-year nested subset | 68 | 11,763 | 156 |

The larger set includes 41 annual and 124 quarterly filings. Each of AMZN, AVGO, DUOL, GOOGL, META, NVDA and SMCI contributed five annual and 15 quarterly reports. MU contributed five annual and 16 quarterly reports. IREN contributed one annual and three quarterly reports within the accepted forms and dates. The acquisition log recorded zero failed or missing downloads. The smaller snapshot starts on July 1, 2024. The original 27-filing experiment remains separate.

The five-year archive occupies about 453 MB before embeddings and traces. Its 376 observations include 168 revenue records, 146 net income records and 62 cash PP&E purchase records. A filing may include multiple eligible concepts. Missing quarterly cash flow amounts remain unavailable if the filing reports only cumulative totals.

An offline rebuild in a fresh directory reproduced the manifest, chunk and fact hashes in the [release pin](../eval/phase_a/pins/release.json). Reconciliation checked 376 observations across 28 issuer/concept combinations against inline statement rows by original accession, concept, start and end date, entity-wide context, USD unit, scale, sign and exact value. This checks consistency between two representations of the same disclosures. It does not independently establish the accounting interpretation of every issuer-specific measure.

## Demonstrations

- Meta's Q3 FY2025 ($19.37 billion) and FY2025 ($72.22 billion) capex disclosures include principal payments on finance leases. In the lexical preview the quarterly and annual passages ranked first and second. The December 31, 2025 cutoff withheld the annual actual. Cash purchases of property, plant and equipment are a separate metric.
- NVIDIA's quarter ending April 26, 2026 resolves to fiscal Q1 FY2027. Calendar-month inference previously assigned Q2.
- The grounded net income comparison for Meta returned an absolute FY2024 to FY2025 difference of $1.902 billion. The percentage change query returned −3.05%. Both provide original fact IDs, operands and a formula. The missing-operand regression test checks refusal to calculate.

## Evaluation design

The 60 new questions include 20 single-period numerical requests, 20 two-period comparisons, 10 narrative questions and 10 deliberately unavailable requests. Each split has half of every category. AMZN, MU and SMCI are reserved for the new held-out split. The historical experiment already covered those companies. The issuer split applies only to the new experiment.

A drafting agent and a separate reviewing agent used the original statements and narratives. Independent agent review covered all 60 labels, 71 supporting evidence groups and all 20 reference calculations. No human validation is claimed. Labels identify the original text by span coordinates and hashes. Review records bind each decision to the canonical label hash. Keep held examples outside tuning, model training and development prompts.

Complete evidence coverage requires a top-ten chunk for every required group before generation. Numerical accuracy requires the correct amount, metric, period and units for every operand plus any requested result at reference precision. Abstentions and missing requested values count as misses when answering is enabled. An unavailable generator is reported separately.

## Reproduce

Use Python 3.10+ and install the project with `python -m pip install -e ".[dev]"`. The archived run used CPython 3.12.3, BeautifulSoup 4.12.3 and lxml 6.1.1 with libxml2 2.11.9. Exact parser versions are included in the pin. For a public rebuild set a valid `SEC_USER_AGENT` in the environment, with name and email. The public pin contains metadata and digests only. A changed source, fact payload affecting selected rows or parser version can cause drift. Use a fresh destination for every replay.

```bash
python scripts/phase_a.py replay --snapshot history --pin eval/phase_a/pins/manifest.json --live
python scripts/phase_a.py subset --snapshot history --output small
python scripts/phase_a.py replay --snapshot replay --pin data/snapshots/history/manifest.json
python scripts/phase_a.py diagnose --snapshot history
python scripts/eval_phase_a.py pilot --snapshot history --small small --lexical
python scripts/eval_phase_a.py summarize --snapshot history --lexical
```

Skip completed build steps on the existing private worktree. Exact offline replay requires the preserved local archive including its raw inputs and cache metadata. The public rebuild redownloads the pinned primaries and current Company Facts, then compares the selected content with the pin. A mismatch blocks use of the destination as a verified release. For a new discovery run on the original checkout's data, use `python scripts/phase_a.py freeze-legacy --raw PATH_TO_ORIGINAL_SEC` before `python scripts/phase_a.py build --snapshot NAME --live`. Discovery can produce a different snapshot.

The public checkout includes development labels and the [benchmark seal](../eval/phase_a/freeze.json). The two held-out files stay private. The commands below run the development comparison using the pinned models. The run IDs and Git revisions in the pilot report refer to the original private experiment. Use the public source and pins for a new run.

The full offline comparison uses the model revisions in the release pin. Populate the Hugging Face cache before that run. Use the project environment with PyTorch, transformers and sentence-transformers. The first dense build is CPU intensive. Embeddings are saved in batches under the snapshot's `vectors/` directory.

```bash
python scripts/eval_phase_a.py pilot --snapshot history --small small
python scripts/eval_phase_a.py summarize --snapshot history
```

### Maintainer release checks

Only maintainers with the two sealed inputs in the ignored paths `eval/phase_a/held.jsonl` and `eval/phase_a/held.reviews.jsonl` can run `python scripts/eval_phase_a.py locked --snapshot history`. Run the summary command again after that step. Keep the Git revision fixed across the pilot and locked steps. Run the locked command only after confirming the pilot settings and code revision. It opens the held-out set **once** and retains its lock even if the run fails. The optional paid variant requires predeclaring `--include-online` on both the pilot and locked commands. Do not combine paid and offline scores. All row-level outputs and judgments stay under ignored `data/`. Only sanitized aggregates belong in reports.

After the locked run and summary, run the independent diagnostics and release gate. The gate rejects a development pilot even if every demo passes.

```bash
python scripts/phase_a.py diagnose --snapshot history --summary data/phase_a/history-v1/summary.json
python scripts/phase_a.py check-release --snapshot history --summary data/phase_a/history-v1/summary.audited.json
```

The controlled full arm shares initial decomposition and ranking budgets with the temporal arm. The temporal arm constrains accessions and reserves evidence slots per requested period. The grounded arm adds original structured facts to that same retrieval strategy. Controlled offline and online trials both disable model-based retries to keep evidence selection comparable. Interactive online queries retain bounded retries. The historical pipeline used different routing and data. Keep the [old results](eval_report.md) separate. The full evaluation includes a dense-only baseline and a diagnostic with known accessions. Report paired differences on matched IDs with 10,000 bootstrap samples and seed 42. Small samples and repeated issuers limit generalization.
