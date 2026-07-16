"""Load labeled evaluation questions."""

from __future__ import annotations

import json
from pathlib import Path

from filingrag.config import EVAL_QUESTIONS_PATH
from filingrag.schemas import EvalQuestion


def load_questions(path: Path | str | None = None) -> list[EvalQuestion]:
    """Load evaluation questions from a JSONL file."""
    src = Path(path) if path is not None else EVAL_QUESTIONS_PATH
    if not src.exists():
        return []

    questions: list[EvalQuestion] = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(EvalQuestion.from_dict(json.loads(line)))
    return questions
