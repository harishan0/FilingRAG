"""Reduce private runs without exporting prompts, IDs, traces or free-form reasons."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from random import Random

from filingrag.eval.experiment import ARMS
from filingrag.eval.labels import COUNTS

DIMENSIONS = ("split", "snapshot", "arm", "kind", "backend", "model")
NUMERIC = {"single", "comparison"}
SCORES = ("coverage", "generated_exact", "lookup_exact", "structured", "fallback", "conflict")
SETTINGS = ("git_sha", "diff_sha256", "generator", "temperature", "prompt_sha256", "retriever",
            "reranker", "candidates", "final_k", "offline_retries", "online_retries")


def _percentile(values, q):
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    i = int(pos)
    if i == pos:
        return ordered[i]
    return ordered[i] + (ordered[i + 1] - ordered[i]) * (pos - i)


def paired(a: dict[str, int], b: dict[str, int]) -> dict:
    """Paired question bootstrap, direction b minus a."""
    if not a or a.keys() != b.keys():
        raise ValueError("need identical nonempty question IDs")
    diffs = [b[k] - a[k] for k in sorted(a)]
    rng = Random(42)
    n = len(diffs)
    draws = [sum(rng.choices(diffs, k=n)) / n for _ in range(10_000)]
    return dict(n=n, delta=sum(diffs) / n, ci=[_percentile(draws, p) for p in (.025, .975)])


def _rate(values):
    values = list(values)
    measured = [v for v in values if v is not None]
    n = len(measured)
    return dict(hits=sum(measured), n=n, missing=len(values) - n,
                rate=sum(measured) / n if n else None)


def _groups(rows, dimensions):
    buckets = defaultdict(list)
    for row in rows:
        key = {d: row[d] for d in dimensions}
        buckets[tuple(key.items())].append(row)
        if "kind" in dimensions:
            key["kind"] = "all"
            buckets[tuple(key.items())].append(row)
    for fields, members in buckets.items():
        yield dict(fields), members


def _statistics(fields, rows):
    elapsed = [r["elapsed_ms"] for r in rows]
    usage = Counter()
    for row in rows:
        usage.update(row["usage"])
    scores = {}
    for metric in SCORES:
        scores[metric] = _rate(r[metric] for r in rows if r["answerable"] and
                               (metric == "coverage" or r["kind"] in NUMERIC))
    return dict(**fields, **scores, n=len(rows), usage=dict(usage),
                errors=sum(r["mode"] == "error" for r in rows),
                abstained=_rate(int(r["mode"] == "abstain") for r in rows
                                if r["backend"] == "online" and r["mode"] != "excerpts"),
                p50_ms=_percentile(elapsed, .5), p95_ms=_percentile(elapsed, .95))


def _difference(rows, dimension, a, b, score):
    def collect(value):
        return {r["id"]: r[score] for r in rows if r[dimension] == value}
    left, right = collect(a), collect(b)
    if not left or left.keys() != right.keys() or None in left.values() or None in right.values():
        return "unrun"
    return paired(left, right)


def _comparisons(rows, metadata):
    answerable = [r for r in rows if r["answerable"] and r["arm"] != "oracle"]
    if not metadata["lexical"] or any(r["arm"] == "full" for r in answerable):
        metric = "lexical_period_effect" if metadata["lexical"] else "temporal_minus_full"
        dimensions = ("split", "snapshot", "kind", "backend", "model")
        for fields, group in _groups(answerable, dimensions):
            yield dict(**fields, metric=metric,
                       estimate=_difference(group, "arm", "full", "temporal", "coverage"))
            numbers = [r for r in group if r["kind"] in NUMERIC]
            if numbers and fields["backend"] == "online":
                yield dict(**fields, metric="grounded_minus_temporal",
                           estimate=_difference(numbers, "arm", "temporal", "grounded",
                                                "generated_exact"))
    matched = set(metadata["matched"])
    subset = [r for r in answerable if r["split"] == "dev" and r["id"] in matched]
    for fields, group in _groups(subset, ("split", "arm", "kind", "backend", "model")):
        yield dict(**fields, metric="history_minus_small",
                   estimate=_difference(group, "snapshot", "small", "history", "coverage"))


def _judgments(rows, reviews):
    """A complete answer review covers all its sources, or source_id='' if uncited."""
    if not reviews:
        return "unrun"
    keys = ("run_id", "id", "arm", "snapshot", "backend")
    def key(item):
        return tuple(item[k] for k in keys)
    sources = {key(r): {c["source_id"] for c in r["citations"]} or {""}
               for r in rows if r["mode"] not in ("excerpts", "error") and r["arm"] != "oracle"}
    decisions = defaultdict(dict)
    for review in reviews:
        judge = (review["reviewer_type"], review["model"])
        source = review["source_id"]
        entry = (key(review), source)
        decision = review["decision"]
        if (judge[0] not in ("human", "agent") or not judge[1] or not review["reviewer"].strip()
                or date.fromisoformat(review["date"]).isoformat() != review["date"]
                or source not in sources.get(key(review), set()) or entry in decisions[judge]
                or decision not in ("supported", "unsupported", "forecast", "false", "clear")):
            raise ValueError("invalid, duplicate or unmatched judgment")
        decisions[judge][entry] = decision

    results = []
    eligible = [r for r in rows if key(r) in sources]
    for fields, group in _groups(eligible, ("split", "snapshot", "arm", "backend", "model")):
        for (kind, model), audited in decisions.items():
            citations, forecasts, false, complete = [], [], [], []
            for row in group:
                observed = []
                for source in sources[key(row)]:
                    decision = audited.get((key(row), source))
                    if source:
                        citations.append(int(decision == "supported") if decision else None)
                    observed.append(decision)
                reviewed = None not in observed
                complete.append(int(reviewed))
                if row["kind"] in NUMERIC:
                    forecasts.append(int("forecast" in observed) if reviewed else None)
                if row["kind"] == "impossible":
                    false.append(int("false" in observed) if reviewed else None)
            if any(complete) or any(c is not None for c in citations):
                results.append(dict(**fields, reviewer_type=kind, judge_model=model,
                                    review_coverage=_rate(complete), citation_support=_rate(citations),
                                    forecast_substitutions=_rate(forecasts), false_answers=_rate(false)))
    return results or "unrun"


def _complete(rows, metadata):
    if metadata["lexical"] or not metadata["held_verified"] or metadata["reviewed"] != 60:
        return False
    for split in ("dev", "held"):
        for backend in (("offline", "online") if metadata.get("include_online") else ("offline",)):
            by_id = {}
            for arm in ARMS:
                part = [r for r in rows if r["split"] == split and r["snapshot"] == "history"
                        and r["arm"] == arm and r["backend"] == backend]
                kinds = {r["id"]: r["kind"] for r in part}
                if (len(part) != 30 or Counter(kinds.values()) != COUNTS
                        or (by_id and kinds != by_id)):
                    return False
                by_id = kinds
            if backend == "offline":
                required = {qid for qid, kind in by_id.items() if kind != "impossible"}
                oracle = [r["id"] for r in rows if r["split"] == split
                          and r["snapshot"] == "history" and r["arm"] == "oracle"
                          and r["backend"] == backend]
                if len(oracle) != len(required) or set(oracle) != required:
                    return False
    return True


def summarize(rows: list[dict], reviews: list[dict], metadata: dict) -> dict:
    comparisons = list(_comparisons(rows, metadata))
    settings = {k: v for k, v in metadata["settings"].items() if k in SETTINGS}
    generated = any(c["metric"] == "grounded_minus_temporal" and c["estimate"] != "unrun"
                    and c["kind"] == "all" for c in comparisons)
    main = [r for r in rows if r["backend"] == "offline" and r["snapshot"] == "history"]
    return dict(
        status="final" if _complete(rows, metadata) else "pilot",
        supplemental=metadata["lexical"], git_sha=settings["git_sha"], settings=settings,
        manifest=metadata["manifest"], snapshots=metadata["snapshots"],
        models=metadata["models"], label_hashes=metadata["label_hashes"],
        reviewed=metadata["reviewed"], matched=len(metadata["matched"]),
        excluded=len(metadata["excluded"]),
        future_leaks=sum(r["future_leaks"] for r in rows),
        uncited_numbers=sum(r["uncited_numbers"] for r in rows),
        invalid_sources=sum(r["invalid_sources"] for r in rows),
        retrieval_measured=not metadata["lexical"] and any(
            r["arm"] == "temporal" and r["coverage"] is not None for r in main),
        lookup_measured=not metadata["lexical"] and any(
            r["arm"] == "grounded" and r["lookup_exact"] is not None for r in main),
        generated_comparison="measured" if generated else "unrun",
        judgments=_judgments(rows, reviews), comparisons=comparisons,
        groups=[_statistics(fields, group) for fields, group in _groups(rows, DIMENSIONS)],
        bootstrap=dict(seed=42, draws=10000, percentiles=[2.5, 97.5], unit="question"),
        limitations=["Small samples", "Questions about the same issuer may be correlated"],
    )
