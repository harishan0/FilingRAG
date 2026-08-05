"""Smoke tests for eval dataset loading."""

from __future__ import annotations

from pathlib import Path

from filingrag.eval.dataset import load_questions

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "questions.jsonl"


def test_load_questions_returns_thirty_labeled_items() -> None:
    questions = load_questions(QUESTIONS)
    assert len(questions) == 30
    assert questions[0].id == "q001"
    assert questions[0].question
    assert questions[0].ground_truth
    assert questions[0].tickers


def test_load_questions_missing_path_returns_empty(tmp_path: Path) -> None:
    assert load_questions(tmp_path / "missing.jsonl") == []


def test_query_types_are_valid() -> None:
    allowed = {"single_hop", "multi_hop", "comparison", "temporal"}
    questions = load_questions(QUESTIONS)
    assert {q.query_type for q in questions} <= allowed
