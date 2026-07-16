"""Query rewriting and multi-hop decomposition."""

from __future__ import annotations

import json

from filingrag.agents.router import KNOWN_TICKERS
from filingrag.config import LLM_MODEL, OPENAI_API_KEY
from filingrag.schemas import RouteResult


def rewrite_query(question: str, route: RouteResult) -> str:
    if not OPENAI_API_KEY:
        return question
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = f"""Rewrite this SEC/earnings research question for retrieval.
Expand tickers and fiscal period shorthand. Keep it one sentence.
Tickers: {route.tickers}
Question: {question}
Return JSON: {{"rewritten": "..."}}"""
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        return data.get("rewritten") or question
    except Exception as exc:
        print(f"[rewriter] LLM failed ({exc})")
        return question


def decompose_query(question: str, route: RouteResult) -> list[str]:
    if route.query_type == "single_hop":
        return [rewrite_query(question, route)]
    if not OPENAI_API_KEY:
        if route.tickers:
            return [f"{t}: {question}" for t in route.tickers]
        return [question]
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = f"""Decompose this multi-part finance question into 2-4 focused retrieval sub-queries.
Known tickers: {KNOWN_TICKERS}
Route type: {route.query_type}
Tickers: {route.tickers}
Question: {question}
Return JSON: {{"sub_queries": ["...", "..."]}}"""
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        subs = data.get("sub_queries") or []
        return subs if isinstance(subs, list) and subs else [question]
    except Exception as exc:
        print(f"[decomposer] LLM failed ({exc})")
        if route.tickers:
            return [f"{t}: {question}" for t in route.tickers]
        return [question]
