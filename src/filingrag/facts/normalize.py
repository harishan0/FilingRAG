"""Select original, entity-wide USD observations from cached SEC Company Facts."""

import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from filingrag.phase_a.contracts import Filing


ALLOWLIST_VERSION = "gaap-v1"
CONCEPTS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "Revenues": "revenue",
    "NetIncomeLoss": "net_income",
    "PaymentsToAcquirePropertyPlantAndEquipment": "cash_ppe",
}


@dataclass(frozen=True)
class Fact:
    cik: str
    accession: str
    metric: str
    taxonomy: str
    concept: str
    start: str
    end: str
    unit: str
    form: str
    filed: str
    url: str
    source_id: str
    value: Decimal


def fixed(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError("Expected a finite USD amount")
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def canonical(record: dict) -> bytes:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def record(fact: Fact) -> dict[str, str]:
    return {**asdict(fact), "value": fixed(fact.value)}


def source_id(fields: dict[str, str]) -> str:
    return "fact:" + sha256(canonical(fields)).hexdigest()


def eligible(filing: Filing) -> bool:
    if not "2021-07-01" <= filing.filed <= "2026-06-30" or filing.fy is None:
        return False
    return (filing.form == "10-K" and filing.fp == "FY") or (
        filing.form == "10-Q" and filing.fp in {"Q1", "Q2", "Q3"}
    )


def _matches(filing: Filing, row: dict) -> bool:
    if (row["form"], row["filed"], row["end"]) != (filing.form, filing.filed, filing.end):
        return False
    if not row.get("start") or any(k in row for k in ("segment", "dimensions", "scenario")):
        return False
    days = (date.fromisoformat(row["end"]) - date.fromisoformat(row["start"])).days + 1
    if filing.form == "10-K":
        return days in {364, 365, 366, 371}
    return days in {89, 90, 91, 92, 98}


def _invalid_number(literal: str):
    raise ValueError(f"Invalid JSON number {literal}")


def normalize(root: Path, filings: list[Filing]) -> list[Fact]:
    by_cik: dict[str, dict[str, Filing]] = {}
    for filing in filings:
        if not re.fullmatch(r"[0-9]{10}", filing.cik):
            raise ValueError("Expected a padded CIK")
        by_cik.setdefault(filing.cik, {})[filing.accession] = filing

    selected: dict[str, Fact] = {}
    for cik, originals in by_cik.items():
        with (root / "companyfacts" / f"{cik}.json").open(encoding="utf-8") as stream:
            payload = json.load(stream, parse_float=Decimal, parse_int=Decimal,
                                parse_constant=_invalid_number)
        if str(payload["cik"]).zfill(10) != cik:
            raise ValueError(f"Company Facts CIK mismatch for {cik}")
        gaap = payload["facts"].get("us-gaap", {})
        for concept, metric in CONCEPTS.items():
            if concept not in gaap:
                continue
            for row in gaap[concept]["units"].get("USD", []):
                filing = originals.get(row["accn"])
                if filing is None or not eligible(filing) or not _matches(filing, row):
                    continue
                if not isinstance(row["val"], Decimal):
                    raise ValueError("Expected a numeric Company Facts value")
                fields = dict(cik=cik, accession=filing.accession, metric=metric,
                              taxonomy="us-gaap", concept=concept, start=row["start"],
                              end=filing.end, unit="USD", form=filing.form,
                              filed=filing.filed, url=filing.url, value=fixed(row["val"]))
                key = source_id(fields)
                value = Decimal(fields.pop("value"))
                selected[key] = Fact(**fields, source_id=key, value=value)
    return [selected[key] for key in sorted(selected)]
