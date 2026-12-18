"""Archive eligible SEC facts and resolve numerical requests against original evidence."""

import json
from dataclasses import asdict
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from filingrag.facts import store
from filingrag.facts.arithmetic import compute, intent
from filingrag.facts.normalize import (
    ALLOWLIST_VERSION, Fact, canonical, eligible, normalize, record, source_id,
)
from filingrag.phase_a.contracts import Amount, Calculation, Filing, Request


def _restore(data: bytes, header: bytes) -> list[Fact]:
    lines = data.splitlines(keepends=True)
    if not lines or lines[0] != header:
        raise ValueError("Fact archive version or filing fingerprints differ")
    rows: list[Fact] = []
    for line in lines[1:]:
        fields = json.loads(line)
        if not isinstance(fields, dict) or not all(isinstance(v, str) for v in fields.values()):
            raise ValueError("Invalid fact record")
        key = fields.pop("source_id", None)
        if key != source_id(fields) or (rows and rows[-1].source_id >= key):
            raise ValueError("Fact ID mismatch, duplicate or out of order")
        try:
            amount = Decimal(fields.pop("value"))
            fact = Fact(**fields, source_id=key, value=amount)
        except (KeyError, TypeError, InvalidOperation) as error:
            raise ValueError("Invalid fact fields") from error
        if canonical(record(fact)) + b"\n" != line:
            raise ValueError("Noncanonical fact record")
        rows.append(fact)
    return rows


def build_facts(root: Path, filings: list[Filing]) -> str:
    """Rebuild the index from the frozen archive, creating the archive only once."""
    header = canonical({
        "parser": "facts-v1",
        "allowlist": ALLOWLIST_VERSION,
        "filings": sorted(sha256(canonical(asdict(f))).hexdigest() for f in filings),
    }) + b"\n"
    archive = root / "facts.jsonl"
    if archive.exists():
        data = archive.read_bytes()
        rows = _restore(data, header)
    else:
        rows = normalize(root, filings)
        data = header + b"".join(canonical(record(row)) + b"\n" for row in rows)
        with archive.open("xb") as stream:
            stream.write(data)
    store.index(root, rows)
    return sha256(data).hexdigest()


def provenance(root: Path, source_id: str, as_of: str) -> Fact | None:
    return store.by_id(root, source_id, as_of)


def _disagree(facts: list[Amount], statements: list[Amount]) -> bool:
    if len({a.value for a in facts}) > 1:
        return True
    with localcontext() as context:
        context.prec = 50
        context.rounding = ROUND_HALF_UP
        for left, right in combinations(statements, 2):
            # Quantize to the coarser printed scale, including positive exponents.
            coarse, precise = sorted((left.value, right.value), key=lambda v: v.as_tuple().exponent,
                                     reverse=True)
            if precise.quantize(coarse) != coarse:
                return True
        return bool(facts) and any(
            facts[0].value.quantize(s.value) != s.value for s in statements
        )


def calculate(root: Path, request: Request, required: list[Filing],
              text_values: list[Amount]) -> Calculation:
    """Reconcile only the requested eligible originals. Text never fills a missing operand."""
    parsed = intent(request.question)
    if request.arm != "grounded" or parsed is None:
        return Calculation("unsupported", [], None, "", "", ["No supported grounded actual requested"])
    if not required:
        return Calculation("missing", [], None, "", "", ["No eligible filings selected"])

    metric, operation = parsed
    selected: list[Amount] = []
    conflicts: list[Amount] = []
    incompatible: list[Amount] = []
    gaps: list[str] = []
    for position, filing in enumerate(required, 1):
        if filing.filed > request.as_of or not eligible(filing):
            gaps.append(f"No eligible filing for requirement {position}")
            continue
        rows = store.lookup(root, filing, metric, request.as_of)
        facts = [Amount(r.metric, r.accession, r.value, r.unit, r.source_id) for r in rows]
        statements = [t for t in text_values if t.accession == filing.accession and t.metric == metric]
        evidence = facts + statements
        if len({row.start for row in rows}) > 1 or any(
            a.unit != "USD" or not a.value.is_finite() for a in evidence
        ):
            incompatible.extend(evidence)
        elif _disagree(facts, statements):
            conflicts.extend(evidence)
        elif not facts:
            gaps.append(f"No eligible {metric} fact for {filing.accession}")
        else:
            selected.append(facts[0])  # lookup orders equal facts by source ID

    if conflicts:
        return Calculation("conflict", conflicts, None, "", "", [f"Conflicting {metric} evidence"])
    if incompatible:
        return Calculation("incompatible", incompatible, None, "", "",
                           ["Evidence has incompatible periods, units or amounts"])
    if gaps:
        return Calculation("missing", selected, None, "", "", gaps)
    return compute(operation, required, selected)
