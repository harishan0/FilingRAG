"""Controlled comparisons with one interpretation and fixed search scopes."""

from __future__ import annotations

from filingrag.agents.resolution import Route, Slot, resolve
from filingrag.agents.sufficiency import check_sufficiency
from filingrag.config import MAX_RETRIES, RERANK_TOP_N
from filingrag.phase_a.contracts import Filing, Request, Selection
from filingrag.retrieval.hybrid import HybridRetriever
from filingrag.retrieval.stages import hit_pairs, rank_pass
from filingrag.schemas import ScoredChunk


def _scope(slot: Slot, eligible: list[Filing], temporal: bool) -> list[Filing]:
    if temporal and slot.period != "any":
        return [slot.filing] if slot.filing is not None else []
    return [
        f for f in eligible if f.ticker == slot.ticker
        and (slot.period != "any" or not slot.form or slot.form == f.form)
    ]


def _merge(groups: list[list[ScoredChunk]], reserve: bool) -> list[ScoredChunk]:
    def order(hit: ScoredChunk) -> tuple[float, str]:
        return -hit.score, hit.chunk.chunk_id

    best: dict[str, ScoredChunk] = {}
    chosen: dict[str, ScoredChunk] = {}
    for group in groups:
        for hit in group:
            cid = hit.chunk.chunk_id
            if cid not in best or hit.score > best[cid].score:
                best[cid] = hit
        if reserve:
            for hit in sorted(group, key=order):
                cid = hit.chunk.chunk_id
                if cid not in chosen:
                    chosen[cid] = hit
                    break
    # Repeated hits may score higher under another question or attempt.
    for hit in sorted(best.values(), key=order):
        if len(chosen) >= RERANK_TOP_N:
            break
        chosen.setdefault(hit.chunk.chunk_id, hit)
    return [best[cid] for cid in chosen]


def _hybrid(
    request: Request, route: Route, retriever: HybridRetriever,
    events: list[dict], online: bool,
) -> list[ScoredChunk]:
    reserve = request.arm in ("temporal", "grounded")
    scopes = [_scope(slot, route.eligible, reserve) for slot in route.slots]
    if not any(scopes):
        return []

    question = request.question
    groups: list[list[ScoredChunk]] = [[] for _ in scopes]
    for attempt in range(MAX_RETRIES + 1):
        for i, slot in enumerate(route.slots):
            query = f"{slot.ticker} {slot.period} {question}"
            groups[i].extend(rank_pass(query, scopes[i], retriever, dense_only=False,
                                       attempt=attempt, slot=i, events=events))
        ranked = _merge(groups, reserve)
        if not online or attempt == MAX_RETRIES:
            break
        usage: dict[str, int] = {}
        grade = check_sufficiency(request.question, ranked, strict=True, usage=usage)
        if usage:
            events.append({"stage": "grade", "attempt": attempt, "status": grade.status, **usage})
        if grade.status == "sufficient":
            break
        question = grade.reformulated_query or request.question
        events.append({
            "stage": "retry", "attempt": attempt + 1,
            "missing_info": grade.missing_info, "reformulated_query": question,
        })
    return ranked


def select_evidence(
    request: Request, filings: list[Filing], retriever: HybridRetriever, *,
    oracle: list[str] | None = None, online: bool = False,
) -> Selection:
    if request.arm not in ("baseline", "full", "temporal", "grounded"):
        raise ValueError("invalid retrieval arm")
    if oracle is not None and request.arm != "temporal":
        raise ValueError("oracle is restricted to the temporal diagnostic")

    route = resolve(request, filings, oracle=oracle)
    required = list(dict.fromkeys(s.filing for s in route.slots if s.filing is not None))
    missing = list(route.missing)
    events = [{
        "stage": "interpretation", "arm": request.arm, "as_of": request.as_of,
        "diagnostic": oracle is not None,
        "slots": [
            {"ticker": s.ticker, "period": s.period, "form": s.form,
             "accession": s.filing.accession if s.filing else None}
            for s in route.slots
        ],
    }]

    if request.arm == "baseline":
        ranked = rank_pass(request.question, route.eligible, retriever, dense_only=True,
                           attempt=0, slot=0, events=events)
    else:
        ranked = _hybrid(request, route, retriever, events, online)

    retrieved = {hit.chunk.accession for hit in ranked}
    for slot in route.slots:
        if slot.filing and slot.filing.accession not in retrieved:
            reason = f"{slot.ticker}/{slot.period}:no_hits"
            if reason not in missing:
                missing.append(reason)
    events.extend({"stage": "rejection", "reason": reason} for reason in missing)
    events.append({"stage": "final", "hits": hit_pairs(ranked)})
    return Selection(required, missing, ranked, events)
