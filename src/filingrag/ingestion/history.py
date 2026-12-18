"""Rate-limited SEC transport and discovery by original filing date."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep

import httpx

from filingrag.phase_a.contracts import Filing

FIRST, LAST = "2021-07-01", "2026-06-30"
ACCESSION = re.compile(r"[0-9]{10}-[0-9]{2}-[0-9]{6}")
FORMS = ("10-K", "10-Q")
_FILENAME = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*")


def canonical(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def stage(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def checked_path(root: Path, target: str) -> Path:
    if not all(_FILENAME.fullmatch(piece) and not piece.endswith(".") for piece in target.split("/")):
        raise ValueError(f"invalid cache target {target}")
    path = root / target
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("cache target outside archive")
    return path


class SecClient:
    """One synchronous request stream for the entire run, including retries."""

    def __init__(self, root: Path, *, offline: bool):
        self.root = root
        self.index = root / "cache.json"
        self.cache = json.loads(self.index.read_bytes()) if self.index.exists() else {}
        if not isinstance(self.cache, dict):
            raise ValueError("invalid cache")
        self.client = None
        self.last = None
        if not offline:
            identity = os.environ.get("SEC_USER_AGENT", "").strip()
            if not identity:
                raise ValueError("set SEC_USER_AGENT before downloading")
            self.client = httpx.Client(headers={"User-Agent": identity}, timeout=30.0)

    def __enter__(self) -> SecClient:
        return self

    def __exit__(self, *args):
        if self.client:
            self.client.close()

    def reject(self, target: str) -> None:
        """Allow a future run to refetch a failed HTTP 200 payload."""
        if self.client is not None and target in self.cache:
            del self.cache[target]
            stage(self.index, canonical(self.cache))

    def get(self, url: str, target: str) -> bytes:
        path = checked_path(self.root, target)
        if target in self.cache:
            entry = self.cache[target]
            if not isinstance(entry, dict) or entry.get("url") != url:
                raise ValueError(f"cache URL mismatch for {target}")
            if not path.is_file() or sha256(data := path.read_bytes()).hexdigest() != entry.get("sha256"):
                raise ValueError(f"cache digest mismatch for {target}")
            return data
        if self.client is None:
            raise ValueError(f"offline cache miss for {target}")
        for attempt in range(3):
            if self.last is not None:
                delay = 0.2 - (monotonic() - self.last)
                if delay > 0:
                    sleep(delay)
            self.last = monotonic()
            try:
                response = self.client.get(url)
                response.raise_for_status()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    if exc.response.status_code != 429 and not exc.response.is_server_error:
                        raise
                if attempt == 2:
                    raise
                sleep(2 ** attempt)
            else:
                break
        data = response.content
        stage(path, data)
        self.cache[target] = {"url": url, "sha256": sha256(data).hexdigest()}
        stage(self.index, canonical(self.cache))
        return data


class MissingPrimary(ValueError):
    def __init__(self, accession: str):
        self.accession = accession
        super().__init__(f"missing primary document for {accession}")


def primary_url(cik: str, accession: str, name: str) -> str:
    if not ACCESSION.fullmatch(accession):
        raise ValueError(f"invalid accession {accession}")
    if not name:
        raise MissingPrimary(accession)
    if not _FILENAME.fullmatch(name):
        raise ValueError(f"invalid SEC primary document for {accession}")
    return (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{accession.replace('-', '')}/{name}")


@contextmanager
def _page(client: SecClient, name: str, cik: str) -> Iterator[dict]:
    """Reject invalid responses only while validating that specific page."""
    target = f"submissions/{name}"
    raw = client.get(f"https://data.sec.gov/{target}", target)
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("invalid submissions JSON")
        if ("cik" in data or name == f"CIK{cik}.json") and str(data.get("cik", "")).zfill(10) != cik:
            raise ValueError("wrong submissions CIK")
        yield data
    except (KeyError, TypeError, AttributeError) as exc:
        client.reject(target)
        raise ValueError(f"malformed submissions page {name}") from exc
    except ValueError:
        client.reject(target)
        raise


def _columns(page: dict):
    keys = ("accessionNumber", "form", "filingDate", "reportDate", "primaryDocument")
    if not isinstance(page, dict) or not all(isinstance(page.get(k), list) for k in keys):
        raise ValueError("missing submissions column")
    columns = [page[k] for k in keys]
    if len({len(c) for c in columns}) != 1:
        raise ValueError("unequal submissions columns")
    return zip(*columns)


def submissions(client: SecClient, ticker: str, cik: str) -> list[Filing]:
    """Select eligible accessions from recent and overlapping historical pages."""
    seen = {}
    rows = []

    def collect(page: dict) -> None:
        for accession, form, filed, end, name in _columns(page):
            # An excluded copy can still contradict the form or date of an eligible one.
            attributes = (form, filed, end, name)
            if accession in seen:
                if seen[accession] != attributes:
                    raise ValueError(f"conflicting accession {accession}")
                continue
            seen[accession] = attributes
            if form not in FORMS or not FIRST <= date.fromisoformat(filed).isoformat() <= LAST:
                continue
            url = primary_url(cik, accession, name)
            if date.fromisoformat(end).isoformat() != end:
                raise ValueError(f"invalid report date for {accession}")
            rows.append(Filing(cik, ticker, accession, form, url, filed, end, None, None, ""))

    pages = []
    with _page(client, f"CIK{cik}.json", cik) as data:
        filings = data["filings"]
        collect(filings["recent"])
        for file in filings.get("files", []):
            start, end = file.get("filingFrom"), file.get("filingTo")
            if (not start or start <= LAST) and (not end or end >= FIRST):
                if not _FILENAME.fullmatch(file["name"]):
                    raise ValueError("invalid SEC page")
                pages.append(file["name"])

    for name in pages:
        with _page(client, name, cik) as page:
            collect(page)
    return sorted(rows, key=lambda f: f.accession)
