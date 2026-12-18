"""Create immutable filing snapshots and read only their pinned evidence."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from filingrag.ingestion.fiscal import PARSER, parse_filing
from filingrag.ingestion.history import (
    ACCESSION, FIRST, FORMS, LAST, MissingPrimary, SecClient, canonical, primary_url,
    stage, submissions,
)
from filingrag.ingestion.sec_edgar import load_tickers
from filingrag.phase_a.contracts import Filing

TICKERS = ("AMZN", "AVGO", "DUOL", "GOOGL", "IREN", "META", "MU", "NVDA", "SMCI")


def _issuers() -> dict[str, str]:
    rows = [row for row in load_tickers() if row["ticker"] in TICKERS]
    issuers = {row["ticker"]: row["cik"] for row in rows}
    if (len(rows) != 9 or len(issuers) != 9 or len(set(issuers.values())) != 9
            or not all(isinstance(c, str) and re.fullmatch("[0-9]{10}", c) for c in issuers.values())):
        raise ValueError("expected nine distinct issuers with ten-digit CIKs")
    return issuers


def _gaps(group: list[Filing], form: str) -> list[str]:
    """Describe observed coverage only. Edge years cover partial filing windows."""
    if not group:
        return ["no filings in window"]
    dates = sorted(f.filed for f in group)
    years = range(int(FIRST[:4]), int(LAST[:4]) + 1)
    gaps = [f"no filing in {y}" for y in years if not any(d.startswith(str(y)) for d in dates)]
    if dates[0][:4] > FIRST[:4]:
        gaps.append(f"first observed filing {dates[0]}")
    if dates[-1][:4] < LAST[:4]:
        gaps.append(f"last observed filing {dates[-1]}")
    focus = sorted((f.fy, f.fp) for f in group if f.fy and f.fp)
    if focus:
        for year in range(focus[0][0], focus[-1][0] + 1):
            for period in (("FY",) if form == "10-K" else ("Q1", "Q2", "Q3")):
                if focus[0] < (year, period) < focus[-1] and (year, period) not in focus:
                    label = f"FY{year}" if period == "FY" else f"{period}-{year}"
                    gaps.append(f"no observed focus {label}")
    return gaps


def _coverage(rows: list[Filing], *, legacy: bool = False) -> dict:
    result = {t: {} for t in TICKERS}
    for ticker in TICKERS:
        for form in FORMS:
            group = [f for f in rows if f.ticker == ticker and f.form == form]
            gaps = [] if legacy else _gaps(group, form)
            result[ticker][form] = {"count": len(group), "gaps": gaps}
    return result


def _strings(values: list) -> bool:
    return isinstance(values, list) and all(isinstance(v, str) for v in values)


def _validate_pin(pin: dict) -> list[Filing]:
    """Check IDs before using any manifest value as part of a path."""
    issuers = _issuers()
    try:
        legacy = pin["version"] == "legacy-v1"
        if (not legacy and pin["version"] != "corpus-v1"
                or not isinstance(pin["parser"], str) or not pin["parser"]):
            raise ValueError("unknown snapshot version or parser")
        rows = [Filing(**item) for item in pin["filings"]]
        ids = [f.accession for f in rows]
        if not rows or ids != sorted(set(ids)):
            raise ValueError("expected unique sorted accessions")
        if (set(pin["originals"]) != set(ids) or set(pin["reviews"]) != set(ids)
                or set(pin["legacy_periods"]) != (set(ids) if legacy else set())):
            raise ValueError("manifest accession mismatch")
        for f in rows:
            if (not ACCESSION.fullmatch(f.accession) or issuers[f.ticker] != f.cik
                    or f.form not in FORMS or not f.url.startswith("https://www.sec.gov/")
                    or date.fromisoformat(f.filed).isoformat() != f.filed
                    or (not legacy and date.fromisoformat(f.end).isoformat() != f.end)
                    or f.fy is not None and type(f.fy) is not int
                    or f.fp not in (None, "FY", "Q1", "Q2", "Q3")
                    or not _strings(pin["reviews"][f.accession])):
                raise ValueError(f"invalid manifest filing {f.accession}")
            if not legacy and (
                f.url != primary_url(f.cik, f.accession, f.url.rsplit("/", 1)[-1])
                or not FIRST <= f.filed <= LAST
                or f.fy is not None and not 1000 <= f.fy <= 9999
                or f.fp is not None and (f.fp == "FY") != (f.form == "10-K")
            ):
                raise ValueError(f"invalid SEC filing or URL {f.accession}")
            if legacy and ((f.end, f.fy, f.fp) != ("", None, None)
                           or not isinstance(pin["legacy_periods"][f.accession], str)):
                raise ValueError("invalid legacy metadata")
            for digest in (f.sha256, pin["originals"][f.accession]):
                if not re.fullmatch("[a-f0-9]{64}", digest):
                    raise ValueError("invalid digest")
        counts = _coverage(rows)
        for ticker in TICKERS:
            for form in FORMS:
                group = pin["coverage"][ticker][form]
                if (group["count"] != counts[ticker][form]["count"]
                        or not _strings(group["gaps"])
                        or legacy and group["count"] != (1 if form == "10-K" else 2)):
                    raise ValueError("expected 27 legacy filings or valid corpus counts")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid manifest structure") from exc
    return rows


def _verify(root: Path, pin: dict) -> list[Filing]:
    rows = _validate_pin(pin)
    suffix = "json" if pin["version"] == "legacy-v1" else "html"
    for f in rows:
        original = root / "originals" / f"{f.accession}.{suffix}"
        text = root / "text" / f"{f.accession}.txt"
        for path, digest in ((original, pin["originals"][f.accession]), (text, f.sha256)):
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"digest mismatch for {path.name}")
    return rows


def _seal(root: Path, pin: dict) -> None:
    """Publish a verified manifest with an atomic, no-replace hard link."""
    _verify(root, pin)
    with NamedTemporaryFile(dir=root, delete=False) as file:
        file.write(canonical(pin))
    try:
        os.link(file.name, root / "manifest.json")
    finally:
        Path(file.name).unlink()


def export_manifest(root: Path) -> dict:
    pin = json.loads((root / "manifest.json").read_bytes())
    _verify(root, pin)
    return pin


def load_filings(root: Path) -> list[Filing]:
    return _verify(root, json.loads((root / "manifest.json").read_bytes()))


def _fresh(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("expected empty snapshot destination")


def freeze_legacy(raw: Path, out: Path) -> list[Filing]:
    """Archive exactly one 10-K and two 10-Qs per issuer without relabeling."""
    _fresh(out)
    files = {}
    rows = []
    periods = {}
    for ticker, cik in _issuers().items():
        for form in FORMS:
            for path in (raw / ticker / form).glob("*/meta.json"):
                original = path.read_bytes()
                meta = json.loads(original)
                if meta.get("ingest_source") == "synthetic_demo":
                    continue
                accession = path.parent.name
                if (not ACCESSION.fullmatch(accession) or accession in files
                        or (meta.get("ticker"), meta.get("cik"), meta.get("form"), meta.get("accession"))
                        != (ticker, cik, form, accession)):
                    raise ValueError(f"legacy identity mismatch or duplicate accession {accession}")
                text_path = path.with_name("text.txt")
                if not text_path.is_file() or not (text := text_path.read_bytes()).strip():
                    raise ValueError("expected 27 complete legacy text and metadata pairs")
                url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                       f"{accession.replace('-', '')}/{accession}-index.html")
                files[accession] = (original, text)
                periods[accession] = meta.get("fiscal_period")
                rows.append(Filing(
                    cik, ticker, accession, form, meta.get("source_url") or url,
                    meta.get("filed_date"), "", None, None, sha256(text).hexdigest(),
                ))
    if len(rows) != 27:
        raise ValueError("expected 27 legacy filings")
    rows.sort(key=lambda f: f.accession)
    pin = dict(
        version="legacy-v1", parser="legacy-bytes-v1", filings=[asdict(f) for f in rows],
        originals={a: sha256(pair[0]).hexdigest() for a, pair in files.items()},
        legacy_periods=periods, reviews={a: [] for a in files}, coverage=_coverage(rows, legacy=True),
    )
    _validate_pin(pin)
    (out / "originals").mkdir()
    (out / "text").mkdir()
    for accession, (original, text) in files.items():
        (out / "originals" / f"{accession}.json").write_bytes(original)
        (out / "text" / f"{accession}.txt").write_bytes(text)
    _seal(out, pin)
    return rows


def _facts(client: SecClient, cik: str) -> None:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    target = f"companyfacts/{cik}.json"
    raw = client.get(url, target)
    try:
        data = json.loads(raw)
        if (not isinstance(data, dict) or str(data.get("cik", "")).zfill(10) != cik
                or not isinstance(data.get("facts"), dict)):
            raise ValueError("invalid Company Facts or CIK")
    except ValueError:
        client.reject(target)
        raise


def _parse(root: Path, candidate: Filing, raw: bytes, *, resume: bool) -> tuple[Filing, list[str]]:
    """Reuse parsed evidence only when inputs, parser and output digest match."""
    text_path = root / "text" / f"{candidate.accession}.txt"
    progress = root / "progress" / f"{candidate.accession}.json"
    inputs = dict(parser=PARSER, candidate=asdict(candidate), original=sha256(raw).hexdigest())
    if (not re.search(rb"<[a-z][\w:-]*\b", raw, re.I)
            or re.search(rb"<title[^>]*>[^<]*(access denied|undeclared automated tool|"
                         rb"request rate threshold exceeded)", raw, re.I)):
        raise ValueError("invalid SEC primary response")
    if resume and progress.exists() and text_path.exists():
        prior = json.loads(progress.read_bytes())
        if prior["inputs"] == inputs and sha256(text_path.read_bytes()).hexdigest() == prior["filing"]["sha256"]:
            return Filing(**prior["filing"]), prior["reviews"]
    row, text, notes = parse_filing(candidate, raw)
    stage(text_path, text)
    stage(progress, canonical(dict(inputs=inputs, filing=asdict(row), reviews=notes)))
    return row, notes


def _manifest(rows: list[Filing], originals: dict, reviews: dict) -> dict:
    rows.sort(key=lambda f: f.accession)
    return dict(
        version="corpus-v1", parser=PARSER, filings=[asdict(f) for f in rows],
        originals=originals, reviews=reviews, legacy_periods={}, coverage=_coverage(rows),
    )


def _incident(issues: dict, exc: Exception, ticker: str, step: str, accession: str = "") -> None:
    missing = isinstance(exc, MissingPrimary) or (
        isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404
    )
    issues["missing" if missing else "failed"].append({
        "ticker": ticker, "stage": step, "accession": getattr(exc, "accession", accession),
        "reason": str(exc),
    })


_INPUT_ERRORS = (httpx.HTTPError, OSError, ValueError, TypeError, KeyError, AttributeError)


def build_snapshot(root: Path, *, offline: bool) -> list[Filing]:
    """Discover once, resume from verified inputs, and publish only complete runs."""
    if (root / "manifest.json").exists():
        pin = export_manifest(root)
        if pin["version"] != "corpus-v1":
            raise ValueError("expected an expanded snapshot")
        return [Filing(**row) for row in pin["filings"]]
    if offline:
        raise ValueError("offline mode requires a sealed manifest")
    issues = {"missing": [], "failed": []}
    rows, originals, reviews = [], {}, {}
    with SecClient(root, offline=False) as client:
        for ticker, cik in _issuers().items():
            try:
                candidates = submissions(client, ticker, cik)
            except _INPUT_ERRORS as exc:
                _incident(issues, exc, ticker, "submissions")
                candidates = []
            for candidate in candidates:
                accession = candidate.accession
                step = "original"
                try:
                    if accession in originals:
                        raise ValueError("duplicate accession across issuers")
                    raw = client.get(candidate.url, f"originals/{accession}.html")
                    step = "parse"
                    row, notes = _parse(root, candidate, raw, resume=True)
                    rows.append(row)
                    reviews[accession] = notes
                    originals[accession] = sha256(raw).hexdigest()
                except _INPUT_ERRORS as exc:
                    if step == "parse" and isinstance(exc, ValueError):
                        client.reject(f"originals/{accession}.html")
                    _incident(issues, exc, ticker, step, accession)
            try:
                _facts(client, cik)
            except _INPUT_ERRORS as exc:
                _incident(issues, exc, ticker, "companyfacts")
    stage(root / "issues.json", canonical(issues))
    if issues["missing"] or issues["failed"]:
        raise ValueError("incomplete SEC snapshot, see issues.json")
    _seal(root, _manifest(rows, originals, reviews))
    return rows


def _copy_cache(source: Path, root: Path, filings: list[Filing]) -> None:
    """Copy just verified archive inputs. Public rebuilds omit discovery pages."""
    with SecClient(source, offline=True) as local:
        urls = {f"originals/{f.accession}.html": f.url for f in filings}
        for cik in _issuers().values():
            urls[f"companyfacts/{cik}.json"] = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        pages = [target for target in local.cache if target.startswith("submissions/")]
        if pages:
            for cik in _issuers().values():
                if f"submissions/CIK{cik}.json" not in pages:
                    raise ValueError(f"missing submissions for {cik}")
        for target in pages:
            urls[target] = f"https://data.sec.gov/{target}"
        if set(urls) != set(local.cache):
            raise ValueError("archive cache entries differ from pinned sources")
        for target, url in urls.items():
            stage(root / target, local.get(url, target))
        stage(root / "cache.json", canonical(local.cache))


def _compare(expected: dict, actual: dict, errors: dict) -> dict:
    differences = {}
    for field in ("parser", "coverage"):
        if expected[field] != actual[field]:
            differences[field] = {"expected": expected[field], "actual": actual[field]}

    def evidence(pin: dict) -> dict:
        return {
            item["accession"]: {
                **item, "original": pin["originals"][item["accession"]],
                "reviews": pin["reviews"][item["accession"]],
            } for item in pin["filings"]
        }

    previous, current = evidence(expected), evidence(actual)
    current.update(errors)
    changed = {
        accession: {"expected": before, "actual": current.get(accession)}
        for accession, before in previous.items() if before != current.get(accession)
    }
    if changed:
        differences["accessions"] = changed
    return differences


def rebuild_snapshot(pin: Path, root: Path, *, offline: bool) -> list[Filing]:
    """Reparse a pinned archive or fetch only pinned primaries and fresh facts."""
    expected = json.loads(pin.read_bytes())
    filings = _validate_pin(expected)
    if expected["version"] != "corpus-v1":
        raise ValueError("only corpus-v1 supports a rebuild")
    archived = (pin.parent / "cache.json").exists() or (pin.parent / "originals").is_dir()
    if (offline or archived) and root.resolve().is_relative_to(pin.parent.resolve()):
        raise ValueError("choose a destination outside the archive")
    _fresh(root)
    if offline:
        if export_manifest(pin.parent) != expected:
            raise ValueError("pin differs from archive")
        _copy_cache(pin.parent, root, filings)

    rows, reviews, originals, errors = [], {}, {}, {}
    with SecClient(root, offline=offline) as client:
        for filing in filings:
            accession = filing.accession
            raw = client.get(filing.url, f"originals/{accession}.html")
            originals[accession] = sha256(raw).hexdigest()
            candidate = replace(filing, fy=None, fp=None, sha256="")
            try:
                row, notes = _parse(root, candidate, raw, resume=False)
            except ValueError as exc:
                errors[accession] = {"original": originals[accession], "parse_error": str(exc)}
                continue
            rows.append(row)
            reviews[accession] = notes
        for cik in _issuers().values():
            _facts(client, cik)
    actual = _manifest(rows, originals, reviews)
    if drift := _compare(expected, actual, errors):
        stage(root / "drift.json", canonical(drift))
        raise ValueError("snapshot drift, see drift.json")
    _seal(root, actual)
    return rows
