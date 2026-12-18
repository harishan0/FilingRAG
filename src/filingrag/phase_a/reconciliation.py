"""Check archived Company Facts against inline XBRL in original filing tables."""

import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from lxml import html


def _statement(path: Path, names: set[str]) -> dict:
    doc = html.fromstring(path.read_bytes(), parser=html.HTMLParser(encoding="utf8", huge_tree=True))
    periods = {}
    for context in doc.iter("xbrli:context", "context"):
        fields = {e.tag.split(":")[-1]: (e.text or "").strip()
                  for e in context.iterdescendants() if isinstance(e.tag, str)}
        if "segment" not in fields and "scenario" not in fields and context.get("id"):
            periods[context.get("id")] = (fields.get("startdate"), fields.get("enddate"))

    usd = set()
    for unit in doc.iter("xbrli:unit", "unit"):
        measures = [e.text_content().strip() for e in unit.iterchildren("xbrli:measure", "measure")]
        if unit.get("id") and measures in (["iso4217:USD"], ["USD"]):
            usd.add(unit.get("id"))

    matches = {}
    for item in doc.iter("ix:nonfraction"):
        name = item.get("name")
        period = periods.get(item.get("contextref"))
        if name not in names or not period or item.get("unitref") not in usd:
            continue
        row = next(item.iterancestors("tr"), None)
        if row is None or item.get("xsi:nil") in {"true", "1"}:
            continue
        digits = "".join(item.text_content().split()).replace(",", "")
        if digits in {"-", "–", "—", "−", "‒"}:
            digits = "0"
        try:
            # Parsing the exponent directly avoids rounding by the decimal context.
            amount = Decimal(f"{item.get('sign', '')}{digits}e{int(item.get('scale', '0'))}")
        except (InvalidOperation, ValueError):
            continue
        snippet = " ".join(" ".join(row.itertext()).split())[:112]
        matches.setdefault((name, *period, amount), (item.get("id", ""), snippet))
    return matches


def reconcile(root: Path) -> dict:
    """Return local evidence for each exact match and IDs of unmatched facts."""
    filings = json.loads((root / "manifest.json").read_bytes())["filings"]
    tickers = {f["accession"]: f["ticker"] for f in filings}
    grouped = defaultdict(list)
    with (root / "facts.jsonl").open(encoding="utf8") as stream:
        next(stream)  # schema header
        for line in stream:
            fact = json.loads(line)
            grouped[fact["accession"]].append(fact)

    checked, missing = {}, []
    for accession, facts in grouped.items():
        if accession not in tickers or not re.fullmatch(r"[A-Za-z0-9_-]+", accession):
            missing.extend(f["source_id"] for f in facts)
            continue
        path = root / "originals" / f"{accession}.html"
        names = {"us-gaap:" + f["concept"] for f in facts}
        evidence = _statement(path, names) if path.is_file() else {}
        for f in facts:
            key = ("us-gaap:" + f["concept"], f["start"], f["end"], Decimal(f["value"]))
            if key not in evidence or f.get("unit", "USD") != "USD" or f.get("taxonomy", "us-gaap") != "us-gaap":
                missing.append(f["source_id"])
                continue
            element_id, text = evidence[key]
            group = f"{tickers[accession]}|{f['concept']}|{f['metric']}"
            checked.setdefault(group, []).append([accession, element_id, f["source_id"], text])
    return {"checked": checked, "missing": missing}
