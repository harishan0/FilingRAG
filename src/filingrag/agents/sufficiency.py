"""LLM-graded context sufficiency check with reformulation."""

from __future__ import annotations

import json

from filingrag.config import LLM_MODEL, OPENAI_API_KEY
from filingrag.schemas import ScoredChunk, SufficiencyResult


def check_sufficiency(
    question: str, chunks: list[ScoredChunk], *,
    strict: bool = False, usage: dict[str, int] | None = None,
) -> SufficiencyResult:
    """Strict online runs require a model response with measured usage."""
    if strict and not OPENAI_API_KEY:
        raise RuntimeError("online sufficiency grading requires OPENAI_API_KEY")
    if not chunks:
        return SufficiencyResult(
            status="insufficient",
            missing_info="No chunks retrieved",
            reformulated_query=question,
        )
    context = "\n\n".join(
        f"[{c.chunk.citation_label()}] {c.chunk.text[:800]}" for c in chunks[:8]
    )
    if not OPENAI_API_KEY:
        q_tokens = set(question.lower().split())
        ctx = " ".join(c.chunk.text.lower() for c in chunks[:5])
        overlap = len(q_tokens & set(ctx.split())) / max(1, len(q_tokens))
        ok = len(chunks) >= 1 and (overlap >= 0.2 or sum(len(c.chunk.text) for c in chunks[:5]) > 150)
        return SufficiencyResult(
            status="sufficient" if ok else "insufficient",
            missing_info="" if ok else "Heuristic: thin context",
            reformulated_query=question if ok else f"More specific evidence for: {question}",
        )
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = f"""Grade whether retrieved context is sufficient to answer.
Return JSON: status ("sufficient"|"insufficient"), missing_info, reformulated_query.
Question: {question}
Context:
{context}
"""
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        if strict:
            tokens = resp.usage.total_tokens
            if (type(tokens) is not int or tokens < 0
                    or data.get("status") not in ("sufficient", "insufficient")
                    or not isinstance(data.get("missing_info", ""), str)
                    or not isinstance(data.get("reformulated_query", ""), str)):
                raise ValueError("invalid grading response")
            if usage is not None:
                usage["total_tokens"] = tokens
        status = data.get("status", "insufficient")
        if status not in ("sufficient", "insufficient"):
            status = "insufficient"
        return SufficiencyResult(
            status=status,  # type: ignore[arg-type]
            missing_info=data.get("missing_info", ""),
            reformulated_query=data.get("reformulated_query") or question,
        )
    except Exception as exc:
        if strict:
            raise RuntimeError("online sufficiency grading failed") from None
        print(f"[sufficiency] LLM failed ({exc})")
        return SufficiencyResult(status="sufficient", missing_info="", reformulated_query=question)
