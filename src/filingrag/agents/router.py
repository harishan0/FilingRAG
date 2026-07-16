"""Query router: classify query type and extract ticker/doc filters."""

from __future__ import annotations

import json
import re

from filingrag.config import LLM_MODEL, OPENAI_API_KEY
from filingrag.schemas import RouteResult

KNOWN_TICKERS = [
    "MU", "IREN", "NBIS", "NVDA", "AVGO", "SMCI", "META", "AMZN", "GOOGL", "DUOL",
]


def _heuristic_route(question: str) -> RouteResult:
    q = question.upper()
    tickers = [t for t in KNOWN_TICKERS if re.search(rf"\b{t}\b", q)]
    aliases = {
        "NVIDIA": "NVDA", "MICRON": "MU", "AMAZON": "AMZN", "ALPHABET": "GOOGL",
        "GOOGLE": "GOOGL", "BROADCOM": "AVGO", "DUOLINGO": "DUOL",
        "IRIS ENERGY": "IREN", "NEBIUS": "NBIS", "SUPER MICRO": "SMCI",
    }
    for name, ticker in aliases.items():
        if name in q and ticker not in tickers:
            tickers.append(ticker)

    lower = question.lower()
    doc_types: list[str] = []
    if "10-k" in lower or "10k" in lower:
        doc_types.append("10-K")
    if "10-q" in lower or "10q" in lower:
        doc_types.append("10-Q")
    if "earnings" in lower or "call" in lower or "transcript" in lower:
        doc_types.append("earnings_call")

    if any(w in lower for w in ("compare", "versus", " vs ", "differ", "both")):
        qtype = "comparison"
    elif any(w in lower for w in ("over time", "across", "trend", "changed", "last three", "quarters")):
        qtype = "temporal"
    elif len(tickers) > 1:
        qtype = "multi_hop"
    else:
        qtype = "single_hop"

    return RouteResult(
        needs_retrieval=True,
        query_type=qtype,  # type: ignore[arg-type]
        tickers=tickers,
        doc_types=doc_types,
    )


def route_query(question: str, use_llm: bool = True) -> RouteResult:
    """Route a user question. Falls back to heuristics without API key."""
    heuristic = _heuristic_route(question)
    if not use_llm or not OPENAI_API_KEY:
        return heuristic
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = f"""Classify this finance RAG question. Return JSON only with keys:
needs_retrieval (bool), query_type (single_hop|multi_hop|comparison|temporal),
tickers (list from {KNOWN_TICKERS}), doc_types (list from 10-K,10-Q,earnings_call).
Question: {question}"""
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        return RouteResult(
            needs_retrieval=bool(data.get("needs_retrieval", True)),
            query_type=data.get("query_type", heuristic.query_type),
            tickers=data.get("tickers") or heuristic.tickers,
            doc_types=data.get("doc_types") or heuristic.doc_types,
        )
    except Exception as exc:
        print(f"[router] LLM failed ({exc}); using heuristic")
        return heuristic
