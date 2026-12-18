"""Review ledger and source-span validation for the Phase A benchmark."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from filingrag.indexing.store import read_chunks
from filingrag.phase_a.contracts import Filing

ISSUERS = {
    "dev": {"AVGO", "DUOL", "GOOGL", "IREN", "META", "NVDA"},
    "held": {"AMZN", "MU", "SMCI"},
}
COUNTS = {"single": 10, "comparison": 10, "narrative": 5, "impossible": 5}
HEX = re.compile("[a-f0-9]{64}")


def digest(item) -> str:
    return sha256(json.dumps(item, ensure_ascii=False, sort_keys=True,
                             allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _require(valid, reason="invalid label"):
    if not valid:
        raise ValueError(reason)


def _date(value):
    _require(isinstance(value, str) and date.fromisoformat(value).isoformat() == value)


def _strings(row, *keys):
    return all(isinstance(row.get(k), str) and row[k].strip() for k in keys)


def _value(row):
    _require(_strings(row, "value", "unit") and re.fullmatch(r"-?\d+(\.\d+)?", row["value"]))
    scale = row.get("scale")
    _require(type(scale) in (int, str) and re.fullmatch(r"\d+", str(scale)) and Decimal(scale) > 0)


def _check(row, split):
    _require(_strings(row, "id", "question", "author", "kind"))
    kind = row["kind"]
    answerable = kind != "impossible"
    _require(kind in COUNTS and row.get("split") == split and row.get("answerable") is answerable)
    _date(row.get("as_of"))
    _require("2021-07-01" <= row["as_of"] <= "2026-06-30", "cutoff outside history window")
    scope, groups, amounts = row.get("scope"), row.get("groups"), row.get("amounts")
    _require(all(isinstance(x, list) for x in (scope, groups, amounts)) and scope)
    for period in scope:
        _require(period.get("ticker") in ISSUERS[split])
        if answerable or period.get("accession"):
            _require(_strings(period, "accession") and type(period.get("fy")) is int)
            _require(period.get("fp") in ("FY", "Q1", "Q2", "Q3"))
            _date(period.get("end"))
        else:
            _require(any(period.get(k) for k in ("end", "fy", "fp")))
    _require(bool(groups) == answerable)
    accs = [p.get("accession") for p in scope]
    for group in groups:
        _require(isinstance(group, list) and group)
        for span in group:
            _require(span.get("accession") in accs and HEX.fullmatch(span.get("sha256", "")))
            _require(type(span.get("start")) is int and type(span.get("stop")) is int
                     and 0 <= span["start"] < span["stop"])
    if kind in ("single", "comparison"):
        n = 1 if kind == "single" else 2
        _require(len(amounts) == len(groups) == len(scope) == len(set(accs)) == n)
        for acc, amount, group in zip(accs, amounts, groups):
            _require(_strings(amount, "metric") and amount.get("accession") == acc)
            _require(all(span["accession"] == acc for span in group))
            _value(amount)
    else:
        _require(not amounts and _strings(row, "rubric"))
    if row.get("operation") is not None or row.get("result") is not None:
        _require(kind == "comparison" and row.get("operation") in ("percent", "percent_change", "difference"))
        _require(isinstance(row.get("result"), dict))
        _value(row["result"])


def _approved(row, records):
    """Only the last complete pass may approve the current label and its evidence."""
    _require(records, "missing review")
    expected = [s["sha256"] for group in row["groups"] for s in group]
    for number, record in enumerate(records, 1):
        _require(type(record.get("pass")) is int and record["pass"] == number, "review pass")
        _date(record.get("date"))
        _require(_strings(record, "reviewer") and
                 record["reviewer"].strip().casefold() != row["author"].strip().casefold() and
                 record.get("reviewer_type") in ("human", "agent") and
                 record.get("decision") in ("accept", "reject") and
                 HEX.fullmatch(record.get("label_sha256", "")) and
                 isinstance(record.get("evidence_ids"), list) and
                 all(HEX.fullmatch(e) for e in record["evidence_ids"]), "invalid review")
        if number > 1:
            _require(record["date"] >= records[number - 2]["date"], "review order")
    last = records[-1]
    _require(last["decision"] == "accept" and last["label_sha256"] == digest(row)
             and last["evidence_ids"] == expected, "stale or unresolved review")


def normalized(question):
    return " ".join(question.casefold().split())


def validate(labels: list[dict], reviews: list[dict], split: str, *, final: bool) -> list[dict]:
    """Pilot inputs must be approved dev subsets. Final inputs must be complete."""
    _require(split in ISSUERS and (final or split == "dev") and labels)
    ledger = defaultdict(list)
    try:
        for record in reviews:
            ledger[record["id"]].append(record)
        seen = set()
        for row in labels:
            _check(row, split)
            question = normalized(row["question"])
            _require(question not in seen, "duplicate question")
            seen.add(question)
            _approved(row, ledger.pop(row["id"], None))
        _require(not ledger, "unknown review id")
        counts = Counter(row["kind"] for row in labels)
        _require(counts == COUNTS if final else counts <= Counter(COUNTS), "invalid split counts")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("invalid label or review") from error
    return labels


class Evidence:
    """Read and check each accession once per experiment, independent of ranking."""

    def __init__(self, root: Path):
        manifest = json.loads((root / "manifest.json").read_bytes())
        self.root = root
        self.filings = {}
        self.chunks = {}
        self.by_accession = defaultdict(list)
        for item in manifest["filings"]:
            filing = Filing(**item)
            acc = filing.accession
            _date(filing.filed)
            _require(re.fullmatch(r"[A-Za-z0-9_-]+", acc) and acc not in self.filings
                     and filing.form in ("10-K", "10-Q")
                     and "2021-07-01" <= filing.filed <= "2026-06-30", "invalid filing")
            self.filings[acc] = filing
        for chunk in read_chunks(root / "chunks.jsonl"):
            _require(chunk.chunk_id and chunk.chunk_id not in self.chunks
                     and chunk.accession in self.filings, "invalid chunk")
            self.chunks[chunk.chunk_id] = chunk
            self.by_accession[chunk.accession].append(chunk)
        self._checked = set()

    def _verify(self, filing):
        acc = filing.accession
        if acc in self._checked:
            return
        raw = (self.root / "text" / f"{acc}.txt").read_bytes()
        _require(sha256(raw).hexdigest() == filing.sha256, "filing digest")
        text = raw.decode()
        for chunk in self.by_accession[acc]:
            _require(chunk.ticker == filing.ticker and chunk.filed_date == filing.filed
                     and chunk.doc_type == filing.form and 0 <= chunk.start < chunk.stop <= len(text)
                     and text[chunk.start:chunk.stop] == chunk.text
                     and sha256(chunk.text.encode()).hexdigest() == chunk.digest, "chunk mismatch")
        self._checked.add(acc)

    def resolve(self, label):
        _check(label, label["split"])
        if not label["answerable"]:
            return []
        for period in label["scope"]:
            filing = self.filings.get(period["accession"])
            _require(filing and filing.filed <= label["as_of"]
                     and all(getattr(filing, k) == period[k] for k in ("ticker", "fy", "fp", "end"))
                     and (filing.form == "10-K") == (filing.fp == "FY"), "ineligible scope")
            self._verify(filing)
        result = []
        for group in label["groups"]:
            ids = set()
            for span in group:
                start, stop = span["start"], span["stop"]
                matches = set()
                for chunk in self.by_accession[span["accession"]]:
                    if chunk.start <= start and stop <= chunk.stop:
                        excerpt = chunk.text[start - chunk.start:stop - chunk.start]
                        if sha256(excerpt.encode()).hexdigest() == span["sha256"]:
                            matches.add(chunk.chunk_id)
                _require(matches, "unmappable evidence span")
                ids.update(matches)
            result.append(ids)
        return result


def resolve(label: dict, root: Path) -> list[set[str]]:
    return Evidence(root).resolve(label)


def freeze(directory: Path, root: Path) -> dict:
    """Seal both reviewed splits once, before any evaluation of the holdout."""
    from tempfile import NamedTemporaryFile

    from filingrag.eval.experiment import ALLOWLIST, RELEASE, _release, read_rows

    target = directory / "freeze.json"
    if target.exists():
        raise FileExistsError(target)
    snapshot = digest(_release(root))
    evidence = Evidence(root)
    ids, questions = set(), set()
    counts, hashes = {}, {}
    for split in ISSUERS:
        inputs = {name: read_rows(directory / f"{name}.jsonl")
                  for name in (split, split + ".reviews")}
        labels = validate(*inputs.values(), split, final=True)
        _require(any(r["kind"] == "single" and r["amounts"][0]["metric"] in ALLOWLIST
                     for r in labels), "missing allowlisted lookup")
        for row in labels:
            question = normalized(row["question"])
            _require(row["id"] not in ids and question not in questions, "duplicate across splits")
            ids.add(row["id"])
            questions.add(question)
            evidence.resolve(row)
        counts[split] = len(labels)
        hashes.update({name: digest(rows) for name, rows in inputs.items()})

    seal = dict(release=RELEASE, snapshot=snapshot, reviewed=len(ids), counts=counts, hashes=hashes)
    # Publish the complete file in one exclusive directory operation, even with racing writers.
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        pending = Path(stream.name)
        stream.write(json.dumps(seal, sort_keys=True, indent=2).encode())
    try:
        target.hardlink_to(pending)
    finally:
        pending.unlink()
    return seal
