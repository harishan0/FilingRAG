# Manual transcript fallback

Place earnings call transcript text files here when Motley Fool / Seeking Alpha / IR scraping fails.

## Naming convention

```
{TICKER}_Q{n}-{YYYY}.txt
```

Examples:
- `IREN_Q1-2025.txt`
- `DUOL_Q4-2024.txt`
- `NBIS_Q2-2025.txt`

## Tips

1. Prefer plain text (not PDF) when possible.
2. Include speaker labels (`CEO Name: ...`) so section-aware chunking works.
3. Re-run `python scripts/fetch_corpus.py` after adding files ? the transcript fallback chain will pick them up.
