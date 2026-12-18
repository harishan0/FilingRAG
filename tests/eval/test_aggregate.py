import json

import pytest

from filingrag.eval.aggregate import paired, summarize


def test_paired():
    assert paired({"q": 0}, {"q": 1}) == dict(n=1, delta=1, ci=[1, 1])
    assert paired({"y": 0, "x": 1}, {"y": 1, "x": 0}) == dict(n=2, delta=0, ci=[-1, 1])
    with pytest.raises(ValueError):
        paired({"q": 0}, {"r": 1})


@pytest.fixture
def rows():
    records = []
    for snapshot in ("history", "small"):
        for arm in ("baseline", "full", "temporal", "grounded", "oracle"):
            records.append(dict(run_id="d", id="q", split="dev", snapshot=snapshot,
                                arm=arm, kind="single", backend="offline", model="none",
                                answerable=True, mode="facts" if arm == "grounded" else "excerpts",
                                elapsed_ms=10, usage={"total_tokens": 0}, future_leaks=0,
                                uncited_numbers=0, invalid_sources=0, citations=[], reasons=[],
                                answer="secret", question="private",
                                coverage=int(snapshot == "history" and arm not in ("baseline", "full")),
                                lookup_exact=0 if arm == "grounded" else None,
                                generated_exact=None, structured=0 if arm == "grounded" else None,
                                fallback=None, conflict=None))
    return records


@pytest.fixture
def metadata():
    return dict(reviewed=1, held_verified=False, matched=["q"], excluded=["r"],
                manifest="abc", snapshots={}, models={}, label_hashes={},
                settings={"git_sha": "revision", "private_key": "secret"}, lexical=False)


def test_pilot(rows, metadata):
    s = summarize(rows, [], metadata)
    assert s["status"] == "pilot"
    assert s["generated_comparison"] == "unrun"
    assert s["retrieval_measured"] and s["lookup_measured"]
    assert s["reviewed"] == 1
    assert s["future_leaks"] == s["uncited_numbers"] == 0
    assert "private" not in json.dumps(s) and "secret" not in json.dumps(s)
    assert s["judgments"] == "unrun"
    assert any(x["metric"] == "temporal_minus_full" and x["snapshot"] == "history"
               and x["estimate"]["delta"] == 1 for x in s["comparisons"])
    assert any(x["metric"] == "history_minus_small" and x["arm"] == "temporal"
               and x["estimate"]["delta"] == 1 for x in s["comparisons"])
    assert all(x["abstained"]["n"] == 0 for x in s["groups"])


def test_incomplete_and_lexical_not_release_evidence(rows, metadata):
    s = summarize(rows, [], metadata | dict(held_verified=True, reviewed=60))
    assert s["status"] == "pilot"
    s = summarize([r | {"backend": "lexical"} for r in rows], [], metadata | {"lexical": True})
    assert not s["retrieval_measured"] and not s["lookup_measured"]
    assert all(c["metric"] != "temporal_minus_full" for c in s["comparisons"])
    assert any(c["metric"] == "lexical_period_effect" and c["snapshot"] == "history"
               and c["estimate"]["delta"] == 1 for c in s["comparisons"])
    assert any(x["lookup_exact"]["n"] == 1 for x in s["groups"])


def test_online_separate_with_abstention_miss(rows, metadata):
    online = [r | dict(backend="online", model="fixed", generated_exact=int(r["arm"] == "grounded"),
                       mode="facts" if r["arm"] == "grounded" else "abstain", lookup_exact=None)
              for r in rows[:4]]
    s = summarize(rows + online, [], metadata)
    assert s["generated_comparison"] == "measured"
    assert any(c["metric"] == "grounded_minus_temporal" and c["estimate"]["delta"] == 1
               for c in s["comparisons"])
    assert all(g["abstained"]["n"] == 0 for g in s["groups"] if g["backend"] == "offline")
    online[2]["generated_exact"] = None
    assert summarize(rows + online, [], metadata)["generated_comparison"] == "unrun"


def test_judgment_scope_and_review_coverage(rows, metadata):
    first = rows[3] | dict(citations=[{"source_id": "a"}, {"source_id": "b"}])
    second = first | dict(id="q2", citations=[])
    bad = first | dict(id="q3", kind="impossible", answerable=False, citations=[], coverage=None)
    judgment = dict(run_id="d", id="q", arm="grounded", snapshot="history",
                    backend="offline", source_id="a", reviewer="independent",
                    reviewer_type="agent", model="judge", date="2026-12-18", decision="supported")
    reviews = [judgment, judgment | dict(source_id="b", decision="forecast"),
               judgment | dict(id="q3", source_id="", decision="false")]
    j = summarize([first, second, bad], reviews, metadata)["judgments"][0]
    assert j["citation_support"]["hits"] == 1 and j["citation_support"]["n"] == 2
    assert j["forecast_substitutions"]["hits"] == j["forecast_substitutions"]["n"] == 1
    assert j["false_answers"]["hits"] == j["false_answers"]["n"] == 1
    assert j["review_coverage"]["hits"] == 2 and j["review_coverage"]["n"] == 3
    with pytest.raises(ValueError):
        summarize([first], [judgment | dict(source_id="unknown")], metadata)
