import json
from datetime import date, timedelta
from itertools import count
from pathlib import Path

import pytest

from filingrag.phase_a.contracts import Filing


STARTS = {
    "2024-01-28": "2023-01-30",
    "2025-02-02": "2024-01-29",
    "2024-11-03": "2024-07-29",
}


def filing(end: str, fy: int, fp: str, accession: str) -> Filing:
    filed = date.fromisoformat(end) + timedelta(days=30)
    form = "10-K" if fp == "FY" else "10-Q"
    return Filing("0000000099", "EX", accession, form, f"https://example.org/{accession}",
                  filed.isoformat(), end, fy, fp, "a" * 64)


@pytest.fixture
def a():
    return filing("2024-01-28", 2024, "FY", "0000000099-24-000001")


@pytest.fixture
def b():
    return filing("2025-02-02", 2025, "FY", "0000000099-25-000001")


@pytest.fixture
def q():
    return filing("2024-11-03", 2025, "Q3", "0000000099-24-000002")


@pytest.fixture
def cache(tmp_path):
    sequence = count()

    def write(*rows: tuple) -> Path:
        root = tmp_path / str(next(sequence))
        directory = root / "companyfacts"
        directory.mkdir(parents=True)
        payloads = {}
        for f, value, *options in rows:
            overrides = dict(options[0]) if options else {}
            payload = payloads.setdefault(f.cik, {"cik": int(f.cik), "facts": {}})
            taxonomy = payload["facts"].setdefault(overrides.pop("taxonomy", "us-gaap"), {})
            concept = taxonomy.setdefault(overrides.pop("concept", "NetIncomeLoss"), {"units": {}})
            unit = concept["units"].setdefault(overrides.pop("unit", "USD"), [])
            unit.append({
                "accn": f.accession, "start": STARTS[f.end], "end": f.end,
                "form": f.form, "filed": f.filed, "val": value, "fy": f.fy, "fp": f.fp,
                **overrides,
            })
        for cik, payload in payloads.items():
            (directory / f"{cik}.json").write_text(json.dumps(payload), encoding="utf-8")
        return root

    return write
