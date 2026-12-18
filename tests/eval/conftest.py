"""Invented, Unicode-sensitive statement spans independent of retrieval."""
import json
from dataclasses import asdict
from hashlib import sha256

import pytest

from filingrag.indexing.store import write_chunks
from filingrag.phase_a.contracts import Filing
from filingrag.schemas import ChunkRecord


def digest(text):
    return sha256(text.encode()).hexdigest()


def statement(year):
    return "§ Net income in USD " + ("1235000" if year == 2025 else "1135000") + " end"


def draft(split, index, kind):
    ticker = "META" if split == "dev" else "MU"
    row = dict(id=f"{split}-{index}", question=f"{ticker} synthetic {index}?",
               author="draft", split=split, kind=kind, as_of="2026-01-31",
               answerable=kind != "impossible", scope=[], groups=[], amounts=[])
    if kind in ("narrative", "impossible"):
        row["rubric"] = "Explain limits"
    if kind == "comparison":
        row.update(operation="difference", result=dict(value="100000", unit="USD", scale=1))
    for year in ([2025, 2023] if kind == "comparison" else [2025]):
        acc = f"{ticker}-{year}"
        row["scope"].append(dict(accession=acc, ticker=ticker, fy=year,
                                 fp="FY", end=f"{year}-12-31"))
        if row["answerable"]:
            content = statement(year)
            row["groups"].append([
                dict(accession=acc, start=i, stop=27, sha256=digest(content[i:27]))
                for i in (2, 6)
            ])
        if kind in ("comparison", "single"):
            row["amounts"].append(dict(metric="net_income", accession=acc, unit="USD",
                                       value="1.24" if year == 2025 else "1.14", scale=10**6))
    return row


@pytest.fixture
def approvals():
    def make(rows):
        return [
            {"id": row["id"], "pass": 1, "reviewer": "check", "reviewer_type": "agent",
             "decision": "accept", "date": "2026-12-18",
             "label_sha256": digest(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":"))),
             "evidence_ids": [span["sha256"] for g in row["groups"] for span in g]}
            for row in rows
        ]
    return make


def labels(split):
    kinds = ["comparison"] * 10 + ["single"] * 10 + ["narrative"] * 5 + ["impossible"] * 5
    return [draft(split, i, k) for i, k in enumerate(kinds)]


@pytest.fixture
def dev():
    return labels("dev")


@pytest.fixture
def held():
    return labels("held")


@pytest.fixture
def pair(dev):
    return dev[0]


@pytest.fixture
def single(dev):
    return dev[10]


def snapshot(root, years):
    (root / "text").mkdir(parents=True)
    filings, chunks = [], []
    for ticker, prefix in [("META", ""), ("MU", "other")]:
        for year in years:
            acc = f"{ticker}-{year}"
            text = statement(year)
            (root / "text" / f"{acc}.txt").write_bytes(text.encode())
            filing = Filing("0000000099", ticker, acc, "10-K", "https://example.org/" + acc,
                            f"{year + 1}-01-31", f"{year}-12-31", year, "FY", digest(text))
            filings.append(asdict(filing))
            for cid, start in ([("a", 0), ("b", 2)] if year == 2025 else [("c", 0)]):
                chunks.append(ChunkRecord(prefix + cid, text[start:], ticker, "10-K",
                                          f"FY{year}", "Statement", filing.filed, "",
                                          accession=acc, start=start, stop=len(text),
                                          digest=digest(text[start:]), source_url=filing.url))
    (root / "manifest.json").write_text(json.dumps({"filings": filings}))
    write_chunks(chunks, root / "chunks.jsonl")
    return root


@pytest.fixture
def history(tmp_path):
    return snapshot(tmp_path / "history", [2023, 2025])


@pytest.fixture
def small(tmp_path):
    return snapshot(tmp_path / "small", [2025])
