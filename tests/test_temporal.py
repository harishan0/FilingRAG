import json
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from filingrag.phase_a.contracts import Filing, Request
from filingrag.pipeline import temporal
from filingrag.retrieval.hybrid import HybridRetriever
from filingrag.retrieval.stages import rank_pass
from filingrag.schemas import ChunkRecord, ScoredChunk, SufficiencyResult

Q = Filing("0001326801", "META", "Q", "10-Q", "https://example.org/Q", "2025-10-30",
           "2025-09-30", 2025, "Q3", "a" * 64)
Y = Filing("0001326801", "META", "Y", "10-K", "https://example.org/Y", "2026-01-30",
           "2025-12-31", 2025, "FY", "b" * 64)


@pytest.fixture
def fx():
    fx = SimpleNamespace(q=Q, y=Y, filings=[], chunks=[], calls=[], events=[], scores={})

    def add(filing, cid, score):
        if filing not in fx.filings:
            fx.filings.append(filing)
        text = {
            "q0": "Q3 2025 capital expenditures were $19.37 billion.",
            "q1": "We expect full-year capital expenditures of $70-72 billion.",
            "y": "FY2025 capital expenditures were $72.22 billion.",
        }.get(cid, "Other discussion " + cid)
        fx.chunks.append(ChunkRecord(
            chunk_id=cid, text=text, ticker=filing.ticker, doc_type=filing.form,
            fiscal_period=f"{filing.fp} {filing.fy}", section="Item 2",
            filed_date=filing.filed, source_path="", accession=filing.accession,
            source_url=filing.url, start=0, stop=len(text), digest=sha256(text.encode()).hexdigest(),
        ))
        fx.scores[cid] = score

    for i in range(10):
        add(Q, f"q{i}", 20 - i)
    add(Y, "y", 1)

    class Index:
        def __init__(self, stage):
            self.stage = stage

        def search(self, query, k, filters):
            fx.calls.append((self.stage, query, k, tuple(filters.accessions)))
            rows = sorted((c for c in fx.chunks if filters.matches(c)), key=lambda c: c.chunk_id)
            return [ScoredChunk(c, 1.0, self.stage) for c in rows[:k]]

    class Reranker:
        def rerank(self, query, candidates, top_n):
            rows = [ScoredChunk(c.chunk, fx.scores[c.chunk.chunk_id], "rerank") for c in candidates]
            return sorted(rows, key=lambda c: -c.score)[:top_n]

    fx.retriever = HybridRetriever(Index("sparse"), Index("dense"), Reranker())

    def rank(scope, dense_only=False):
        return rank_pass("query", scope, fx.retriever, dense_only=dense_only, attempt=0,
                         slot=0, events=fx.events)

    def pick(arm, day="2026-06-30", question="Meta Q3 and FY2025 reported capex", **kwargs):
        fx.calls.clear()
        return temporal.select_evidence(Request(question, day, arm), fx.filings, fx.retriever, **kwargs)

    fx.pick = pick
    fx.add = add
    fx.rank = rank
    return fx


def test_empty_scope_is_closed(fx):
    assert fx.rank([]) == []
    assert fx.calls == []


def test_stages(fx):
    assert fx.rank([fx.y])[0].chunk.chunk_id == "y"
    assert [(k, a) for _, _, k, a in fx.calls] == [(50, ("Y",))] * 2
    assert [e["stage"] for e in fx.events] == ["sparse", "dense", "rrf", "rerank"]
    assert fx.events[2]["hits"] == [["y", pytest.approx(2 / 61)]]
    assert fx.events[3]["hits"] == [["y", 1.0]]
    assert all((e["slot"], e["attempt"], e["query"], e["accessions"]) == (0, 0, "query", ["Y"])
               for e in fx.events)
    json.dumps(fx.events, allow_nan=False)


def test_no_implicit_model(fx):
    fx.retriever.reranker = None
    with pytest.raises(ValueError, match="reranker"):
        fx.rank([fx.q])
    assert not fx.calls
    assert len(fx.rank([fx.q], dense_only=True)) == 10
    assert fx.calls == [("dense", "query", 10, ("Q",))]


@pytest.mark.parametrize("stage", ["sparse", "dense", "rrf", "rerank"])
@pytest.mark.parametrize("change", [
    {"accession": "Y"}, {"filed_date": "2026-10-31"}, {"ticker": "NVDA"}, {"doc_type": "10-K"}
])
def test_validate_scope_before_tracing_every_stage(fx, monkeypatch, stage, change):
    invalid = ScoredChunk(replace(fx.chunks[0], **change), 1.0, stage)

    def inject(*args, **kwargs):
        return [invalid]

    if stage == "rerank":
        monkeypatch.setattr(fx.retriever.reranker, "rerank", inject)
    elif stage == "rrf":
        monkeypatch.setattr("filingrag.retrieval.stages.reciprocal_rank_fusion", inject)
    else:
        monkeypatch.setattr(fx.retriever, "retrieve_" + stage, inject)
    with pytest.raises(ValueError, match="scope"):
        fx.rank([fx.q])
    assert all(e["stage"] != stage for e in fx.events)


def test_non_finite_score_is_not_json(fx):
    fx.scores["q0"] = float("nan")
    with pytest.raises(ValueError, match="score"):
        fx.rank([fx.q])
    json.dumps(fx.events, allow_nan=False)


def ids(selection):
    return [hit.chunk.chunk_id for hit in selection.ranked]


def test_controlled_coverage(fx):
    f = fx.pick("full")
    assert ids(f) == [f"q{i}" for i in range(10)]
    assert f.missing == ["META/FY2025:no_hits"]
    assert all(a == ("Q", "Y") for _, _, _, a in fx.calls)
    controls = [c[:3] for c in fx.calls]
    t = fx.pick("temporal")
    assert [c[:3] for c in fx.calls] == controls
    assert len(controls) == 4
    assert ids(t) == ["q0", "y"] + [f"q{i}" for i in range(1, 9)]
    assert t.required == [fx.q, fx.y] and not t.missing
    assert [s.chunk.source_url for s in t.ranked[:2]] == [fx.q.url, fx.y.url]
    assert "19.37" in t.ranked[0].chunk.text and "72.22" in t.ranked[1].chunk.text
    assert t.events[0]["stage"] == "interpretation"
    assert [s["accession"] for s in t.events[0]["slots"]] == ["Q", "Y"]
    assert t.events[-1]["stage"] == "final"
    assert [pair[0] for pair in t.events[-1]["hits"]] == ids(t)
    assert ids(fx.pick("grounded")) == ids(t)
    json.dumps(t.events, allow_nan=False)


def test_four_distinct_slots(fx):
    for year in (2024, 2025):
        y = replace(fx.y, fy=year, end=f"{year}-12-31", filed=f"{year+1}-01-30")
        if year == 2024:
            fx.add(replace(y, accession="P"), "p", 2)
        cid = f"n{year}"
        fx.add(replace(y, ticker="NVDA", cik="0001045810", accession=cid), cid, 0)
    s = fx.pick("temporal", question="META and NVDA FY2024 and FY2025")
    assert ids(s) == ["p", "y", "n2024", "n2025"]
    assert len(s.required) == len(s.ranked) == 4


def test_diagnostic_only(fx):
    s = fx.pick("temporal", question="NVDA Q1 2026")
    assert not s.ranked and not fx.calls
    assert any(e["stage"] == "rejection" and "clarify" in e["reason"] for e in s.events)
    d = fx.pick("temporal", question="unclear", oracle=["Y"])
    assert d.events[0]["diagnostic"] and ids(d) == ["y"]
    for arm in ("baseline", "full", "grounded"):
        with pytest.raises(ValueError, match="oracle"):
            fx.pick(arm, oracle=["Y"])
    with pytest.raises(ValueError, match="arm"):
        fx.pick("other")


@pytest.mark.parametrize("arm", ["baseline", "full", "temporal", "grounded"])
def test_no_future_any_stage(fx, arm):
    s = fx.pick(arm, "2025-12-31")
    assert fx.calls and all(a == ("Q",) for _, _, _, a in fx.calls)
    assert "y" not in ids(s)
    assert all(cid != "y" for e in s.events for cid, _ in e.get("hits", []))
    if arm == "baseline":
        assert [(m, k) for m, _, k, _ in fx.calls] == [("dense", 10)]
    if arm in ("temporal", "grounded"):
        assert s.missing == ["META/FY2025:unavailable"]
    with pytest.raises(ValueError, match="as_of"):
        fx.pick(arm, "2025-13-01")
    assert not fx.calls
    assert not fx.pick(arm, "2021-01-01").ranked and not fx.calls


def test_unscoped_and_no_hits(fx):
    assert len(ids(fx.pick("temporal", question="META supply risks"))) == 10
    assert ids(fx.pick("temporal", question="META 10-K risks")) == ["y"]
    fx.chunks.clear()
    s = fx.pick("temporal")
    assert s.required == [fx.q, fx.y] and not s.ranked
    assert s.missing == ["META/Q3-FY2025:no_hits", "META/FY2025:no_hits"]


def test_only_baseline_searches_without_interpretation(fx):
    question = "Unknown issuer FY2024"
    for arm in ("full", "temporal", "grounded"):
        assert not fx.pick(arm, question=question).ranked and not fx.calls
    assert fx.pick("baseline", question=question).ranked
    assert fx.calls == [("dense", question, 10, ("Q", "Y"))]


def test_merge_max_score_and_break_ties_by_id(fx, monkeypatch):
    rerank = fx.retriever.reranker.rerank

    def score(query, candidates, top_n):
        fx.scores.update(q1=21 if query.startswith("META FY2025") else 0, q2=21)
        return rerank(query, candidates, top_n)

    monkeypatch.setattr(fx.retriever.reranker, "rerank", score)
    result = fx.pick("full")
    assert ids(result)[:3] == ["q1", "q2", "q0"]
    assert len(set(ids(result))) == len(result.ranked) == 10


def test_slot_order_precedes_score_and_deduplicates_required_filings(fx):
    result = fx.pick("temporal", question="Meta FY2025 and Q3 FY2025")
    assert ids(result)[:2] == ["y", "q0"]
    assert result.required == [Y, Q]
    result = fx.pick("temporal", question="Meta FY2025 and year ended 2025-12-31")
    assert ids(result) == ["y"] and result.required == [Y]


@pytest.mark.parametrize("arm", ["full", "temporal", "grounded"])
def test_retry_cannot_expand(fx, arm, monkeypatch):
    grade = Mock(return_value=SufficiencyResult("insufficient", "thin", "NVDA FY2026"))
    monkeypatch.setattr(temporal, "check_sufficiency", grade)
    fx.pick(arm, fx.q.filed)
    grade.assert_not_called()
    s = fx.pick(arm, fx.q.filed, online=True)
    assert grade.call_count == 2
    retries = [e for e in s.events if e["stage"] == "retry"]
    assert [e["attempt"] for e in retries] == [1, 2]
    assert all(e["missing_info"] == "thin" and e["reformulated_query"] == "NVDA FY2026"
               for e in retries)
    assert all(a == ("Q",) for _, _, _, a in fx.calls)
    assert any("NVDA" in q for _, q, _, _ in fx.calls)
    assert len(set(ids(s))) == len(s.ranked) == 10
    assert s.missing == ["META/FY2025:unavailable"]


def test_retry_preserves_weaker_period(fx, monkeypatch):
    grade = Mock(side_effect=[SufficiencyResult("insufficient", "", "META Q3"),
                              SufficiencyResult("sufficient")])
    monkeypatch.setattr(temporal, "check_sufficiency", grade)
    s = fx.pick("temporal", online=True)
    assert ids(s)[:2] == ["q0", "y"]
    assert [e["attempt"] for e in s.events if e["stage"] == "retry"] == [1]
    assert [e["accessions"] for e in s.events if e["stage"] == "dense"] == [
        ["Q"], ["Y"], ["Q"], ["Y"]
    ]


def test_retry_accumulates_evidence_and_defers_no_hits(fx, monkeypatch):
    annual = fx.chunks.pop()
    original = "Meta Q3 and FY2025 reported capex"

    def grade(question, hits, **kwargs):
        assert question == original
        if "y" in [hit.chunk.chunk_id for hit in hits]:
            return SufficiencyResult("sufficient")
        fx.chunks[:] = [annual]
        return SufficiencyResult("insufficient", "annual", "Meta year")

    monkeypatch.setattr(temporal, "check_sufficiency", grade)
    s = fx.pick("grounded", online=True)
    assert not s.missing and ids(s)[:2] == ["q0", "y"] and len(s.ranked) == 10


def test_retry_bypasses_baseline_and_rejected_requests(fx, monkeypatch):
    grade = Mock(side_effect=AssertionError("unexpected grade"))
    monkeypatch.setattr(temporal, "check_sufficiency", grade)
    assert fx.pick("baseline", online=True).ranked
    assert not fx.pick("temporal", question="NVDA Q1 2026", online=True).ranked
    assert not fx.pick("temporal", day="2021-06-30", online=True).ranked
    grade.assert_not_called()


def test_failed_interpretation_does_not_search_wrong_report(fx):
    for question in ["Meta FY2025 compared to XYZ FY2024", "META year ended on 2025-09-30"]:
        result = fx.pick("temporal", question=question)
        assert result.missing and not result.ranked and not fx.calls
    assert fx.pick("temporal", question="META FY2025 net income for Q3").required == [Q]


@pytest.fixture
def grade_api(monkeypatch):
    import sys
    from filingrag.agents import sufficiency

    monkeypatch.setattr(sufficiency, "OPENAI_API_KEY", "synthetic-key")
    create = Mock()
    api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kwargs: api))
    return create


def _response(status, tokens):
    message = SimpleNamespace(content=json.dumps({"status": status}))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                           usage=SimpleNamespace(total_tokens=tokens))


def test_online_grader_usage_per_attempt(fx, grade_api):
    grade_api.side_effect = [_response("insufficient", 33), _response("sufficient", 18)]
    assert all(e["stage"] != "grade" for e in fx.pick("full").events)
    result = fx.pick("full", online=True)
    assert [(e["attempt"], e["total_tokens"]) for e in result.events
            if e["stage"] == "grade"] == [(0, 33), (1, 18)]


@pytest.mark.parametrize("failure", [
    RuntimeError("synthetic-key private error"),
    _response("bad status", 4), _response("sufficient", None),
])
def test_online_grader_failure_is_sanitized(fx, grade_api, capsys, failure):
    grade_api.side_effect = [failure]
    with pytest.raises(RuntimeError, match="sufficiency") as error:
        fx.pick("temporal", online=True)
    captured = capsys.readouterr()
    assert "synthetic-key" not in str(error.value) + captured.out + captured.err


def test_online_grader_requires_key_legacy_keeps_default(fx, monkeypatch):
    from filingrag.agents import sufficiency

    monkeypatch.setattr(sufficiency, "OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError, match="sufficiency"):
        fx.pick("grounded", online=True)
    legacy = sufficiency.check_sufficiency("unrelated", fx.rank([Y]))
    assert legacy.status == "insufficient" and legacy.missing_info.startswith("Heuristic")
