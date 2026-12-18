"""Matched Phase A trials. Raw traces and review inputs belong only in ignored data/."""
from __future__ import annotations

import json
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Callable
from uuid import uuid4

from filingrag.eval.labels import Evidence, digest, validate
from filingrag.eval.metrics import covered, numeric
from filingrag.phase_a.contracts import Request, Run

ARMS = ("baseline", "full", "temporal", "grounded")
ALLOWLIST = {"revenue", "net_income", "cash_ppe"}
RELEASE = "history-v1"


def _text_source(evidence, cite, ranked, filing):
    source = cite["source_id"]
    cid = source.rsplit("@", 1)[0]
    chunk = evidence.chunks.get(cid)
    if not chunk or cid not in ranked or chunk.accession != filing.accession:
        return False
    evidence._verify(filing)
    start, stop = cite.get("start"), cite.get("stop")
    return (type(start) is int and type(stop) is int
            and chunk.start <= start < stop <= chunk.stop
            and source == f"{cid}@{start}-{stop}"
            and cite.get("section") == chunk.section
            and cite.get("quote") == chunk.text[start-chunk.start:stop-chunk.start])


def _cited_value(cite):
    try:
        value = Decimal(str(cite.get("value")))
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def _audit(evidence: Evidence, result: Run, cutoff: str, ranked):
    """Verify every exposed source. Count distinct future accessions per response."""
    leaks, invalid, verified = set(), set(), {}

    def eligible(acc):
        filing = evidence.filings.get(acc)
        if not filing:
            invalid.add(acc)
        elif filing.filed > cutoff:
            leaks.add(acc)
        else:
            return filing
        return None

    for filing in result.selection.required:
        eligible(filing.accession)
    hits = {cid for stage in result.selection.events for cid, _ in stage.get("hits", [])}
    for cid in hits.union(ranked):
        chunk = evidence.chunks.get(cid)
        if chunk:
            eligible(chunk.accession)
        else:
            invalid.add(cid)
    for cite in result.citations:
        source = cite.get("source_id", "")
        filing = eligible(cite.get("accession"))
        if not filing or not source or cite.get("url") != filing.url:
            invalid.add(source)
            continue
        if source.startswith("fact:"):
            from filingrag.facts.service import provenance

            fact = provenance(evidence.root, source, cutoff)
            if (fact and fact.source_id == source and fact.url == filing.url
                    and all(getattr(fact, key) == getattr(filing, key)
                            for key in ("cik", "filed", "accession", "form", "end"))
                    and all(getattr(fact, key) == cite.get(key)
                            for key in ("start", "end", "concept", "unit"))
                    and fact.value == _cited_value(cite)):
                verified[source] = (filing.accession, fact.metric, fact.unit, fact.value)
                continue
        elif _text_source(evidence, cite, ranked, filing):
            verified[source] = (filing.accession, cite.get("metric"), cite.get("unit"),
                                _cited_value(cite))
            continue
        invalid.add(source)

    amounts = set(result.amounts)
    calc = result.calculation
    if calc:
        amounts.update(calc.operands)
    supported = set()
    for amount in amounts:
        claim = (amount.accession, amount.metric, amount.unit, amount.value)
        if (eligible(amount.accession) and amount.source_id not in invalid
                and verified.get(amount.source_id) == claim):
            supported.add(amount)
    uncited = len(amounts - supported)
    if calc and calc.value is not None:
        if calc.formula == "values":
            valid = (len(calc.operands) == 1 and calc.value == calc.operands[0].value
                     and calc.unit == calc.operands[0].unit)
        else:
            valid = bool(calc.formula) and len(calc.operands) == 2
        if calc.status != "ok" or not valid or not supported.issuperset(calc.operands):
            uncited += 1
    return supported, dict(future_leaks=len(leaks), uncited_numbers=uncited,
                           invalid_sources=len(invalid))


def _score(evidence, label, result, arm, online, ranked, groups):
    supported, audit = _audit(evidence, result, label["as_of"], ranked)
    expected = {(x["metric"], x["accession"]) for x in label["amounts"]}
    lookup = arm == "grounded" and expected and all(m in ALLOWLIST for m, _ in expected)
    facts = {(a.metric, a.accession) for a in supported if a.source_id.startswith("fact:")}
    text = {(a.metric, a.accession) for a in supported if not a.source_id.startswith("fact:")}
    conflict = result.calculation is not None and result.calculation.status == "conflict"
    return dict(
        **audit,
        coverage=int(covered(groups, ranked)) if groups else None,
        generated_exact=numeric(label, result, enabled=online and result.mode != "excerpts"),
        lookup_exact=numeric(label, result, enabled=lookup and not online),
        structured=int(expected <= facts and not conflict) if lookup else None,
        fallback=int(bool(text & expected) and not conflict) if lookup else None,
        conflict=int(conflict) if lookup else None,
    )


def _trial(evidence, label, run, *, online=False, lexical=False, diagnostic=True):
    groups = evidence.resolve(label)
    arms = ARMS[1:] if lexical else ARMS
    if groups and not lexical and diagnostic:
        arms += ("oracle",)
    rows = []
    for arm in arms:
        oracle = [s["accession"] for s in label["scope"]] if arm == "oracle" else None
        request = Request(label["question"], label["as_of"], "temporal" if oracle else arm)
        generate = online and oracle is None
        start = perf_counter()
        if lexical:
            result = run(evidence.root, request, lexical=True, online=False)
        else:
            # Keep ranking deterministic even when the generator is enabled.
            # A second stochastic grader could change the matched evidence.
            options = {"allow_retries": False} if generate else {}
            result = run(evidence.root, request, oracle=oracle, online=generate, **options)
        elapsed = (perf_counter() - start) * 1000
        selection = result.selection
        ranked = [hit.chunk.chunk_id for hit in selection.ranked]
        if len(ranked) > 10 or len(set(ranked)) != len(ranked):
            raise ValueError("invalid retrieval budget")
        signature = (ranked, [hit.score for hit in selection.ranked], selection.required, selection.missing)
        if arm == "temporal":
            temporal = signature
        if arm == "grounded" and temporal != signature:
            raise ValueError("grounded retrieval differs from temporal")
        rows.append(dict(
            id=label["id"], split=label["split"], kind=label["kind"], as_of=request.as_of,
            question=request.question, answerable=label["answerable"], arm=arm,
            stages=selection.events, ranked=ranked, missing=selection.missing,
            required=[f.accession for f in selection.required],
            elapsed_ms=elapsed, answer=result.answer, mode=result.mode, usage=result.usage,
            citations=result.citations, reasons=result.reasons,
            amounts=[asdict(a) for a in result.amounts],
            calculation=asdict(result.calculation) if result.calculation else None,
            **_score(evidence, label, result, arm, generate, ranked, groups),
        ))
    return rows


def trial(root: Path, label: dict, run: Callable, *, online: bool = False) -> list[dict]:
    return _trial(Evidence(root), label, run, online=online)


def _matched(dev, history, small):
    subset = {k: f for k, f in history.filings.items() if f.filed >= "2024-07-01"}
    if small.filings != subset:
        raise ValueError("small must be the exact nested history subset")
    selected = []
    for label in dev:
        if not history.resolve(label):
            continue
        if all(p["accession"] in subset for p in label["scope"]):
            small.resolve(label)
            selected.append(label["id"])
    return selected


def matched(dev: list[dict], history: Path, small: Path) -> list[str]:
    return _matched(dev, Evidence(history), Evidence(small))


def claim(path: Path) -> None:
    path.touch(exist_ok=False)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _read(directory, split, seal):
    inputs = {name: read_rows(directory / f"{name}.jsonl")
              for name in (split, split + ".reviews")}
    hashes = {k: digest(v) for k, v in inputs.items()}
    if seal and any(seal["hashes"][k] != v for k, v in hashes.items()):
        raise ValueError("benchmark differs from freeze")
    return validate(*inputs.values(), split, final=bool(seal)), hashes


def _release(root):
    release = json.loads((root / "release.json").read_bytes())
    for key, path in (("manifest", "manifest.json"), ("chunks", "chunks.jsonl"),
                      ("facts", "facts.jsonl")):
        if sha256((root / path).read_bytes()).hexdigest() != release[key]:
            raise ValueError("snapshot integrity check failed")
    return release


def _preflight(directory, history, small, settings, include_online, lexical):
    if lexical and include_online:
        raise ValueError("lexical is an offline dev diagnostic only")
    path = directory / "freeze.json"
    seal = json.loads(path.read_bytes()) if path.exists() else None
    releases = {"history": _release(history), "small": _release(small)}
    main = releases["history"]
    snapshots = {k: digest(v) for k, v in releases.items()}
    if seal is not None and (seal.get("release") != RELEASE or seal.get("reviewed") != 60
                             or seal.get("snapshot") != snapshots["history"]):
        raise ValueError("invalid benchmark seal or history revision")
    dev, hashes = _read(directory, "dev", seal)
    config = dict(settings=settings, include_online=include_online, lexical=lexical,
                  manifest=main["manifest"], snapshots=snapshots, models=main["models"],
                  label_hashes=hashes, seal=digest(seal) if seal else None)
    return dev, config, seal


def _write(path, item):
    with path.open("x", encoding="utf-8") as out:
        json.dump(item, out, allow_nan=False, sort_keys=True)


def _persist(target, split, labels, sources, run, config, selected):
    """Rows and metadata are immutable. Publish the completion marker last."""
    run_id = uuid4().hex
    metadata = dict(config, run_id=run_id, matched=selected, reviewed=len(labels),
                    excluded=[r["id"] for r in labels if r["id"] not in selected] if split == "dev" else [])
    target.mkdir(parents=True, exist_ok=True)
    _write(target / f"{run_id}.json", metadata)
    rows_path = target / f"{run_id}.jsonl"
    with rows_path.open("x", encoding="utf-8") as out:
        for snapshot, evidence in sources.items():
            for label in labels:
                if snapshot == "small" and label["id"] not in selected:
                    continue
                for online in ([False, True] if config["include_online"] else [False]):
                    backend = "online" if online else "lexical" if config["lexical"] else "offline"
                    model = config["settings"]["generator"] if online else "none"
                    for row in _trial(evidence, label, run, online=online,
                                      lexical=config["lexical"], diagnostic=not online):
                        row.update(snapshot=snapshot, backend=backend, model=model, run_id=run_id)
                        out.write(json.dumps(row, default=str, allow_nan=False) + "\n")
                out.flush()
    marker = dict(run_id=run_id, metadata=digest(metadata),
                  rows=sha256(rows_path.read_bytes()).hexdigest())
    pending = target / f"{run_id}.pending"
    _write(pending, marker)
    pending.replace(target / f"{split}.complete")
    return target


def _completed(target, split):
    marker = json.loads((target / f"{split}.complete").read_bytes())
    run_id = marker["run_id"]
    meta = json.loads((target / f"{run_id}.json").read_bytes())
    rows = target / f"{run_id}.jsonl"
    if digest(meta) != marker["metadata"] or sha256(rows.read_bytes()).hexdigest() != marker["rows"]:
        raise ValueError("changed trial data")
    return read_rows(rows), meta


def pilot(directory, output, history, small, run, settings, *, include_online=False, lexical=False):
    dev, config, seal = _preflight(directory, history, small, settings, include_online, lexical)
    target = output / ("pilot-lexical" if lexical else RELEASE if seal else "pilot")
    if (target / "opened").exists():
        raise FileExistsError("release already opened")
    sources = {"history": Evidence(history), "small": Evidence(small)}
    selected = _matched(dev, **sources)
    return _persist(target, "dev", dev, sources, run, config, selected)


def locked(directory, output, history, small, run, settings, *, include_online=False):
    _, config, seal = _preflight(directory, history, small, settings, include_online, False)
    if not seal:
        raise ValueError("benchmark is not frozen")
    target = output / RELEASE
    _, pilot_meta = _completed(target, "dev")
    if any(pilot_meta[k] != v for k, v in config.items()):
        raise ValueError("pilot settings or revision changed")
    claim(target / "opened")
    held, hashes = _read(directory, "held", seal)
    config["label_hashes"].update(hashes)
    return _persist(target, "held", held, {"history": Evidence(history)}, run, config, [])


def saved(target):
    rows, metadata = _completed(target, "dev")
    metadata["held_verified"] = False
    if (target / "opened").exists() and (target / "held.complete").exists():
        more, held = _completed(target, "held")
        if not metadata["seal"] or held["seal"] != metadata["seal"]:
            raise ValueError("release seal mismatch")
        metadata.update(held_verified=True, reviewed=metadata["reviewed"] + held["reviewed"],
                        label_hashes=held["label_hashes"])
        rows.extend(more)
    return rows, metadata
