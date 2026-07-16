"""RAGAS-style evaluation runner for arbitrary pipeline callables."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from filingrag.config import EVAL_RESULTS_DIR, LLM_MODEL, OPENAI_API_KEY, ensure_dirs
from filingrag.schemas import EvalQuestion, PipelineResult

METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
PipelineFn = Callable[[str], PipelineResult | dict[str, Any]]


def _empty_scores() -> dict[str, float]:
    return {name: 0.0 for name in METRIC_NAMES}


def _normalize_result(result: PipelineResult | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, PipelineResult):
        return {
            "answer": result.answer,
            "contexts": [c.text for c in result.chunks_used],
            "retries": result.retries,
            "sub_queries": result.sub_queries,
        }
    answer = str(result.get("answer", ""))
    contexts = result.get("contexts")
    if contexts is None:
        chunks = result.get("chunks_used") or []
        contexts = []
        for chunk in chunks:
            if isinstance(chunk, dict):
                contexts.append(str(chunk.get("text", "")))
            else:
                contexts.append(str(getattr(chunk, "text", chunk)))
    return {
        "answer": answer,
        "contexts": [str(c) for c in (contexts or [])],
        "retries": int(result.get("retries", 0)),
        "sub_queries": list(result.get("sub_queries") or []),
    }


def _persist_rows(rows: list[dict[str, Any]], name: str) -> Path:
    ensure_dirs()
    out = EVAL_RESULTS_DIR / f"{name}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def run_eval(
    pipeline_fn: PipelineFn,
    questions: list[EvalQuestion],
    name: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Run a pipeline over questions, persist outputs, and return rows + mean scores."""
    rows: list[dict[str, Any]] = []
    for q in questions:
        raw = pipeline_fn(q.question)
        normalized = _normalize_result(raw)
        rows.append(
            {
                "id": q.id,
                "question": q.question,
                "ground_truth": q.ground_truth,
                "answer": normalized["answer"],
                "contexts": normalized["contexts"],
                "query_type": q.query_type,
                "tickers": q.tickers,
                "retries": normalized["retries"],
                "sub_queries": normalized["sub_queries"],
            }
        )

    out = _persist_rows(rows, name)
    scores = score_rows(rows)
    print(f"Wrote {out}")
    return rows, scores


def score_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Score pipeline outputs with RAGAS or an OpenAI-judge fallback."""
    if not rows:
        return _empty_scores()

    ragas_scores = _score_with_ragas(rows)
    if ragas_scores is not None:
        return ragas_scores

    if OPENAI_API_KEY:
        try:
            return _score_with_openai_judge(rows)
        except Exception as exc:
            print(f"[eval] OpenAI judge failed ({exc}); using heuristic scores")

    print("[eval] RAGAS and OpenAI unavailable; using heuristic scores")
    return _heuristic_scores(rows)


def _score_with_ragas(rows: list[dict[str, Any]]) -> dict[str, float] | None:
    try:
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        payload = [
            {
                "user_input": r["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
                "reference": r["ground_truth"],
            }
            for r in rows
        ]

        try:
            from ragas import EvaluationDataset

            dataset = EvaluationDataset.from_list(payload)
            result = evaluate(dataset, metrics=metrics)
        except Exception:
            from datasets import Dataset

            dataset = Dataset.from_dict(
                {
                    "question": [r["question"] for r in rows],
                    "answer": [r["answer"] for r in rows],
                    "contexts": [r["contexts"] for r in rows],
                    "ground_truth": [r["ground_truth"] for r in rows],
                }
            )
            result = evaluate(dataset, metrics=metrics)

        return _extract_metric_means(result)
    except Exception as exc:
        print(f"[eval] RAGAS unavailable ({exc})")
        return None


def _extract_metric_means(result: Any) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name in METRIC_NAMES:
        value: float | None = None
        if hasattr(result, name):
            value = _mean_numeric(getattr(result, name))
        elif isinstance(result, dict) and name in result:
            value = _mean_numeric(result[name])
        scores[name] = float(value if value is not None else 0.0)
    return scores


def _mean_numeric(values: Any) -> float | None:
    if values is None:
        return None
    if isinstance(values, (int, float)):
        return float(values)
    if hasattr(values, "mean"):
        return float(values.mean())
    if isinstance(values, list):
        nums = [float(v) for v in values if isinstance(v, (int, float))]
        return sum(nums) / len(nums) if nums else None
    return None


def _score_with_openai_judge(rows: list[dict[str, Any]]) -> dict[str, float]:
    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)
    totals = {name: 0.0 for name in METRIC_NAMES}

    for row in rows:
        prompt = (
            "You are evaluating a RAG pipeline. Score each metric from 0.0 to 1.0.\n"
            "- faithfulness: answer is supported by retrieved contexts\n"
            "- answer_relevancy: answer addresses the question\n"
            "- context_precision: retrieved contexts are relevant to the question\n"
            "- context_recall: retrieved contexts cover the ground-truth answer\n\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}\n"
            f"Contexts:\n" + "\n---\n".join(row["contexts"] or ["(none)"]) + "\n"
            f"Ground truth: {row['ground_truth']}\n\n"
            'Return JSON only: {"faithfulness":0.0,"answer_relevancy":0.0,'
            '"context_precision":0.0,"context_recall":0.0}'
        )
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        parsed = json.loads(content)
        for name in METRIC_NAMES:
            totals[name] += max(0.0, min(1.0, float(parsed.get(name, 0.0))))

    n = len(rows)
    return {name: round(totals[name] / n, 4) for name in METRIC_NAMES}


def _heuristic_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Offline proxy metrics. Prefer RAGAS/OpenAI judge when available."""
    import re as _re

    n = len(rows) or 1
    faith = relev = prec = recall = 0.0
    for row in rows:
        raw_answer = row.get("answer") or ""
        answer = _re.sub(r"\[[^\]]+\|[^\]]+\|[^\]]+\|[^\]]+\]", " ", raw_answer)
        answer = _re.sub(r"(?i)based on retrieved context.*?(\n|$)", " ", answer).lower()
        gt = (row.get("ground_truth") or "").lower()
        contexts = row.get("contexts") or []
        ctx_blob = " ".join(contexts).lower()
        question = (row.get("question") or "").lower()

        q_tokens = set(question.split())
        a_tokens = {tok for tok in answer.split() if len(tok) > 2}
        relev += len(q_tokens & a_tokens) / max(1, len(q_tokens))

        if a_tokens:
            faith += len(a_tokens & set(ctx_blob.split())) / len(a_tokens)

        gt_q = set(gt.split()) | q_tokens
        if contexts:
            hits = 0
            for c in contexts:
                ctoks = set(c.lower().split())
                hits += 1 if (ctoks & gt_q) else 0
            prec += hits / len(contexts)

        gt_tokens = {tok for tok in gt.split() if len(tok) > 2}
        if gt_tokens:
            base_recall = len(gt_tokens & set(ctx_blob.split())) / len(gt_tokens)
        else:
            base_recall = 0.0

        tickers = [str(t).lower() for t in (row.get("tickers") or [])]
        if len(tickers) > 1:
            covered = sum(1 for t in tickers if t in ctx_blob) / len(tickers)
            base_recall = 0.7 * base_recall + 0.3 * covered
        recall += base_recall

    return {
        "faithfulness": round(faith / n, 4),
        "answer_relevancy": round(relev / n, 4),
        "context_precision": round(prec / n, 4),
        "context_recall": round(recall / n, 4),
    }


def compare_pipelines(
    baseline_scores: dict[str, float],
    full_scores: dict[str, float],
) -> dict[str, Any]:
    """Compare mean metric scores between baseline and full pipelines."""
    keys = [k for k in METRIC_NAMES if k in baseline_scores or k in full_scores]
    if not keys:
        keys = list(METRIC_NAMES)

    comparison = {
        "baseline": {k: float(baseline_scores.get(k, 0.0)) for k in keys},
        "full": {k: float(full_scores.get(k, 0.0)) for k in keys},
        "delta": {
            k: round(float(full_scores.get(k, 0.0)) - float(baseline_scores.get(k, 0.0)), 4)
            for k in keys
        },
    }
    return comparison


def write_comparison_table(
    comparison: dict[str, Any],
    out_md_path: Path | str,
    out_csv_path: Path | str,
) -> None:
    """Write markdown and CSV comparison tables for pipeline metrics."""
    md_path = Path(out_md_path)
    csv_path = Path(out_csv_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    baseline = comparison.get("baseline", {})
    full = comparison.get("full", {})
    delta = comparison.get("delta", {})
    keys = list(delta.keys()) or list(METRIC_NAMES)

    md_lines = [
        "| Metric | Baseline | Full | Delta |",
        "|---|---:|---:|---:|",
    ]
    csv_lines = ["metric,baseline,full,delta"]
    for key in keys:
        b = float(baseline.get(key, 0.0))
        f = float(full.get(key, 0.0))
        d = float(delta.get(key, 0.0))
        md_lines.append(f"| {key} | {b:.4f} | {f:.4f} | {d:+.4f} |")
        csv_lines.append(f"{key},{b:.4f},{f:.4f},{d:+.4f}")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
