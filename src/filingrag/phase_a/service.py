"""Run point-in-time experiments or an explicitly separate BM25-only preview."""

from dataclasses import asdict, replace
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
import re
from uuid import uuid4

from filingrag.agents.resolution import effective_request, resolve
from filingrag.facts.arithmetic import compute, intent
from filingrag.facts.service import calculate, provenance
from filingrag.generation.verified import text_run
from filingrag.indexing.bm25_index import BM25Index
from filingrag.indexing.store import read_chunks
from filingrag.ingestion.snapshot import load_filings
from filingrag.phase_a.archive import verify_release
from filingrag.phase_a.contracts import Filing, Request, Run, Selection
from filingrag.phase_a.index import open_retriever
from filingrag.pipeline.temporal import select_evidence
from filingrag.schemas import RetrievalFilters, ScoredChunk


@lru_cache(maxsize=3)
def _filings(root, manifest_hash):
    return load_filings(root)


def verified_filings(root: Path) -> list[Filing]:
    return _filings(root, verify_release(root)["manifest"])


@lru_cache(maxsize=2)
def _lexical_index(root, as_of, stamp):
    return BM25Index([c for c in read_chunks(root / "chunks.jsonl") if c.filed_date <= as_of])


_ROWS = {
    "net_income": r"net (?:income|loss)(?: \((?:income|loss)\))?(?: and comprehensive (?:income|loss))?",
    "revenue": r"(?:total )?(?:net )?(?:revenues?|sales)",
    "cash_ppe": r"(?:purchases?|payments|expenditures) (?:of|for) property,?(?: plant,?)? and equipment",
}
_STATEMENT = re.compile(r"statements? of (?:operations|income|cash flows|earnings)", re.I)


def _prioritize_rows(index, filters, metric, hits):
    """Use row shapes as retrieval hints only. Never read operands from a row match."""
    if metric not in _ROWS:
        return hits
    pattern = re.compile(rf"^\s*{_ROWS[metric]}\s*\$?\s*\(?-?\d", re.I | re.M)
    ranked = {hit.chunk.chunk_id: hit for hit in hits}
    # A label may have no BM25 token in common with its synonym in the question.
    bonus = max((hit.score for hit in hits), default=0) + 1
    for chunk in index.matching_chunks(filters):
        if pattern.search(chunk.text):
            hit = ranked.get(chunk.chunk_id)
            score = (hit.score if hit else 0) + bonus
            if _STATEMENT.search(chunk.text):
                score += bonus
            ranked[chunk.chunk_id] = ScoredChunk(chunk, score, "statement")
    return sorted(ranked.values(), key=lambda h: (-h.score, h.chunk.chunk_id))


def _preview(root, request, filings):
    route = resolve(request, filings)
    events = [dict(stage="interpretation", backend="lexical", as_of=request.as_of)]
    constrain_period = request.arm != "full"
    needed, reserved, scores = [], {}, {}
    question = re.sub(r"\bcapex\b", "capital expenditures", request.question, flags=re.I)
    parsed = intent(request.question)
    index = _lexical_index(root, request.as_of, (root / "chunks.jsonl").stat().st_mtime_ns)
    for i, slot in enumerate(route.slots):
        scope = []
        if slot.filing:
            needed.append(slot.filing)
            scope = [slot.filing.accession]
        elif slot.period == "any":
            scope = [f.accession for f in route.eligible
                     if f.ticker == slot.ticker and (not slot.form or slot.form == f.form)]
        if not constrain_period and slot.period != "any":
            scope = [f.accession for f in route.eligible if f.ticker == slot.ticker]
        if not scope:
            continue
        # Issuer and fiscal focus are already filters. Rank the reported measure and
        # duration instead of matching repeated issuer names or annual boilerplate.
        query = question
        if slot.filing:
            f = slot.filing
            query = re.sub(rf"\b({f.ticker}|FY\s*\d{{4}}|Q[123]|reported|and)\b", " ", query, flags=re.I)
            end = date.fromisoformat(f.end)
            duration = "year ended" if f.fp == "FY" else "three months ended"
            query = f"{query} {query} {duration} {end:%B} {end.day} {end.year}"
        filters = RetrievalFilters(accessions=scope)
        hits = index.search(query, k=50, filters=filters)
        events.append(dict(stage="sparse", slot=i, hits=[[h.chunk.chunk_id, h.score] for h in hits]))
        if parsed:
            hits = _prioritize_rows(index, filters, parsed[0], hits)
            events.append(dict(stage="statement", slot=i, metric=parsed[0],
                               candidates=[h.chunk.chunk_id for h in hits if h.source == "statement"]))
        hits = hits[:10]
        if not hits:
            route.missing.append(f"{slot.ticker}/{slot.period}:no_hits")
        else:
            if constrain_period:
                reserved[hits[0].chunk.chunk_id] = hits[0]
            for hit in hits:
                key = hit.chunk.chunk_id
                if key not in scores or hit.score > scores[key].score:
                    scores[key] = hit
    for h in sorted(scores.values(), key=lambda hit: (-hit.score, hit.chunk.chunk_id)):
        reserved.setdefault(h.chunk.chunk_id, h)
    ranked = list(reserved.values())[:10]
    events.append(dict(stage="final", hits=[[h.chunk.chunk_id, h.score] for h in ranked]))
    return Selection(needed, route.missing, ranked, events)


def _render(calc, filings):
    lines = []
    for a in calc.operands:
        f = filings[a.accession]
        period = f"FY{f.fy}" if f.fp == "FY" else f"{f.fp} FY{f.fy}"
        lines.append(f"{f.ticker} {period} {a.metric}: {a.value:,f} {a.unit} [{a.source_id}]")
    if calc.formula and calc.formula != "values":
        lines.append(f"{calc.formula} = {calc.value:,.4f} {calc.unit}")
    return "\n".join(lines)


def _combine(root, request, filings, result):
    selected = result.selection
    missing = [m for m in selected.missing if not m.endswith(":no_hits")]
    if missing and result.answer:
        result.mode = "partial"
    if request.arm == "grounded":
        calc = calculate(root, request, selected.required, result.amounts)
        if missing and calc.status == "ok":
            calc = replace(calc, status="missing", value=None, formula="", reasons=missing)
        result.calculation = calc
        result.reasons.extend(calc.reasons)
        sources = []
        for a in calc.operands:
            if not a.source_id.startswith("fact:"):
                continue
            f = provenance(root, a.source_id, request.as_of)
            if (not f or f.accession not in filings or f.accession != a.accession
                    or (f.value, f.unit, f.metric) != (a.value, a.unit, a.metric)):
                raise ValueError("Unverifiable structured source")
            sources.append(dict(source_id=a.source_id, accession=f.accession, url=f.url,
                                start=f.start, end=f.end, concept=f.concept, unit=f.unit, value=f.value))
        if calc.status in {"conflict", "incompatible"}:
            result.mode, result.answer, result.amounts = "abstain", None, []
            result.citations.extend(sources)
            return
        if calc.status == "ok" or (calc.status == "missing" and calc.operands and not result.amounts):
            result.answer = _render(calc, filings)
            result.amounts, result.citations = calc.operands, sources
            result.mode = "facts" if calc.status == "ok" else "partial"
            return
        if result.amounts:
            result.reasons.append("Validated text fallback")
        elif calc.status == "missing" and not result.answer:
            result.mode = "abstain"
    if result.amounts:
        cited = {a.accession for a in result.amounts}
        for filing in selected.required:
            if filing.accession not in cited:
                result.mode = "partial"
                result.reasons.append(f"No verified amount for {filing.ticker} {filing.fp} {filing.fy}")
    parsed = intent(request.question)
    if parsed and result.amounts:
        metric, operation = parsed
        by_id = {a.accession: a for a in result.amounts if a.metric == metric}
        if missing or not selected.required or any(f.accession not in by_id for f in selected.required):
            result.mode = "partial"
            return
        amounts = [by_id[f.accession] for f in selected.required]
        if any(a not in amounts for a in result.amounts):
            result.answer, result.mode = None, "abstain"
            result.amounts = []
            result.reasons.append("Ambiguous text operands")
            return
        calc = compute(operation, selected.required, amounts)
        result.calculation = calc
        if calc.status == "ok":
            result.answer = _render(calc, filings)
        else:
            result.mode, result.amounts, result.answer = "abstain", [], None
            result.reasons.extend(calc.reasons)


def run(root: Path, request: Request, *, oracle: list[str] | None = None,
        online: bool = False, lexical: bool = False, allow_retries: bool = True) -> Run:
    if request.arm not in {"baseline", "full", "temporal", "grounded"}:
        raise ValueError("Invalid pipeline")
    if (date.fromisoformat(request.as_of).isoformat() != request.as_of
            or not "2021-07-01" <= request.as_of <= "2026-06-30"):
        raise ValueError("Cutoff must be within 2021-07-01 through 2026-06-30")
    original_request = request
    request = effective_request(request)
    if request.as_of < "2021-07-01":
        raise ValueError("Cutoff precedes the snapshot")
    eligible = [f for f in verified_filings(root) if f.filed <= request.as_of]
    filings = {f.accession: f for f in eligible}
    if lexical:
        if request.arm not in {"full", "temporal", "grounded"} or oracle is not None or online:
            raise ValueError("Lexical preview supports offline full, temporal and grounded queries only")
        selected = _preview(root, request, eligible)
    else:
        retriever = open_retriever(root, request.as_of)
        selected = select_evidence(request, eligible, retriever, oracle=oracle,
                                   online=online and allow_retries)
    if any(hit.chunk.accession not in filings or hit.chunk.filed_date != filings[hit.chunk.accession].filed
           for hit in selected.ranked) or any(f.accession not in filings for f in selected.required):
        raise ValueError("Evidence outside eligible filings")
    result = text_run(request, selected, online=online)
    result.usage["grader_tokens"] = sum(e.get("total_tokens", 0) for e in selected.events
                                        if e.get("stage") == "grade")
    result.usage["total_tokens"] = result.usage.get("total_tokens", 0) + result.usage["grader_tokens"]
    _combine(root, request, filings, result)
    output = root / "traces"
    output.mkdir(exist_ok=True)
    (output / f"{uuid4().hex}.json").write_text(
        json.dumps({"original_request": asdict(original_request), "request": asdict(request),
                    **asdict(result)}, default=str, allow_nan=False),
        encoding="utf8")
    return result
