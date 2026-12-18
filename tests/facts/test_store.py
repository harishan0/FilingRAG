import json
from dataclasses import replace
from decimal import Decimal as D
from hashlib import sha256
from shutil import copyfile

import pytest

from filingrag.facts.service import build_facts, provenance
from filingrag.facts.store import lookup


def test_rebuild(cache, a, b, tmp_path):
    root = cache((a, 100), (b, 90), (a, 100))
    digest = build_facts(root, [a, b])
    assert digest == build_facts(cache((b, 90), (a, 100)), [b, a])
    assert digest != build_facts(cache((a, 100), (b, 91)), [a, b])
    copyfile(root / "facts.jsonl", tmp_path / "facts.jsonl")
    assert build_facts(tmp_path, [a, b]) == digest
    assert lookup(tmp_path, a, "net_income", a.filed) == lookup(root, a, "net_income", a.filed)
    with pytest.raises(ValueError):
        build_facts(tmp_path, [a])
    assert (tmp_path / "facts.jsonl").read_bytes() == (root / "facts.jsonl").read_bytes()


def test_bound_lookup(cache, a):
    root = cache((a, 9007199254740993))
    build_facts(root, [a])
    row, = lookup(root, a, "net_income", a.filed)
    assert (row.value, row.url, row.start, row.end) == (D("9007199254740993"), a.url, "2023-01-30", a.end)
    assert row.source_id.startswith("fact:")
    assert provenance(root, row.source_id, a.filed) == row
    assert provenance(root, row.source_id, a.end) is None
    assert lookup(root, a, "net_income", a.end) == []
    assert lookup(root, replace(a, cik="0000000000"), "net_income", a.filed) == []
    assert lookup(root, a, "' OR 1=1 --", a.filed) == []


@pytest.mark.parametrize("key", ["parser", "allowlist", "value", "source_id"])
def test_reject_archive_drift(cache, a, key):
    root = cache((a, 42))
    digest = build_facts(root, [a])
    archive = root / "facts.jsonl"
    assert digest == sha256(archive.read_bytes()).hexdigest()
    assert b"\r" not in archive.read_bytes()
    header, row = map(json.loads, archive.read_text(encoding="utf-8").splitlines())
    target = row if key in row else header
    target[key] = "43"
    changed = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                      for r in (header, row)).encode()
    archive.write_bytes(changed)
    with pytest.raises(ValueError):
        build_facts(root, [a])
    assert archive.read_bytes() == changed


def test_frozen_ignores_new_cache_and_filing_drift(cache, a):
    root = cache((a, 42.125))
    digest = build_facts(root, [a])
    payload = root / "companyfacts" / f"{a.cik}.json"
    payload.write_bytes(b"malformed replacement")
    assert build_facts(root, [a]) == digest
    assert lookup(root, a, "net_income", a.filed)[0].value == D("42.125")
    with pytest.raises(ValueError):
        build_facts(root, [replace(a, sha256="b" * 64)])


def test_read_only_and_required_cache(tmp_path, a):
    with pytest.raises(FileNotFoundError):
        build_facts(tmp_path, [a])
    assert not (tmp_path / "facts.jsonl").exists()
