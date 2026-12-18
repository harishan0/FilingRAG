"""Derived SQLite index for a single frozen fact archive."""

import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from filingrag.facts.normalize import Fact, record
from filingrag.phase_a.contracts import Filing


def index(root: Path, rows: list[Fact]) -> None:
    with closing(sqlite3.connect(root / "facts.sqlite3")) as db, db:
        # Explicit transaction includes the DDL, even with sqlite3 legacy transaction control.
        db.execute("BEGIN IMMEDIATE")
        db.execute("DROP TABLE IF EXISTS facts")
        db.execute("""
            CREATE TABLE facts (
                source_id TEXT PRIMARY KEY, cik TEXT, accession TEXT, metric TEXT,
                taxonomy TEXT, concept TEXT, start TEXT, end TEXT, unit TEXT,
                form TEXT, filed TEXT, url TEXT, value TEXT
            )
        """)
        db.executemany("""
            INSERT INTO facts VALUES (
                :source_id, :cik, :accession, :metric, :taxonomy, :concept, :start,
                :end, :unit, :form, :filed, :url, :value
            )
        """, map(record, rows))
        db.execute("CREATE INDEX by_filing ON facts(cik, accession, metric)")


def _read(root: Path, sql: str, params: tuple[str, ...]) -> list[Fact]:
    uri = (root / "facts.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [Fact(**{**row, "value": Decimal(row["value"])}) for row in db.execute(sql, params)]


def lookup(root: Path, filing: Filing, metric: str, as_of: str) -> list[Fact]:
    return _read(root, """
        SELECT * FROM facts
        WHERE cik = ? AND accession = ? AND form = ? AND end = ?
          AND filed = ? AND metric = ? AND filed <= ?
        ORDER BY source_id
    """, (filing.cik, filing.accession, filing.form, filing.end, filing.filed, metric, as_of))


def by_id(root: Path, source_id: str, as_of: str) -> Fact | None:
    rows = _read(root, "SELECT * FROM facts WHERE source_id = ? AND filed <= ?", (source_id, as_of))
    return rows[0] if rows else None
