import pytest

from filingrag.agents.periods import Need, parse_needs as p
from filingrag.agents.router import route_query


def test_shared_year_and_paired_clauses():
    assert p("Meta Q3 and FY2025 reported capex") == [
        Need("META", 2025, "Q3"), Need("META", 2025, "FY")
    ]
    assert p("Google FY2024 vs NVIDIA fiscal Q1 2027") == [
        Need("GOOGL", 2024, "FY"), Need("NVDA", 2027, "Q1")
    ]
    assert p("META and NVDA FY2024 and FY2025") == [
        Need("META", 2024, "FY"), Need("META", 2025, "FY"),
        Need("NVDA", 2024, "FY"), Need("NVDA", 2025, "FY"),
    ]
    assert p("Broadcom supply risks") == [Need("AVGO")]


def test_issuer_aliases_are_whole_words_in_mention_order():
    query = "iris energy and Google, ALPHABET and Super Micro Computer Inc. and METADATA"
    assert route_query(query, use_llm=False).tickers == ["IREN", "GOOGL", "SMCI"]
    assert p("NVIDIA Corporation (NVDA) compared to Alphabet Inc. in FY 2024") == [
        Need("NVDA", 2024, "FY"), Need("GOOGL", 2024, "FY")
    ]


@pytest.mark.parametrize("question,expected", [
    ("What was Meta's reported capex for Q3 and the full year 2025?",
     [Need("META", 2025, "Q3"), Need("META", 2025, "FY")]),
    ("Compare net income for fiscal years 2024 and 2025 for Meta Platforms Inc.",
     [Need("META", 2024, "FY"), Need("META", 2025, "FY")]),
    ("Compare FY2025 vs FY2024 revenue of Broadcom",
     [Need("AVGO", 2025, "FY"), Need("AVGO", 2024, "FY")]),
    ("Compare FY2024 for Google to FY2025 for NVIDIA",
     [Need("GOOGL", 2024, "FY"), Need("NVDA", 2025, "FY")]),
    ("What did NVIDIA report for FY2027 Q1, ended 2026-04-26?",
     [Need("NVDA", 2027, "Q1", "2026-04-26")]),
    ("Show NVIDIA's quarter ended 2026-04-26",
     [Need("NVDA", end="2026-04-26", form="10-Q")]),
    ("Nvidia Q1 and Q2 of FY2026", [Need("NVDA", 2026, "Q1"), Need("NVDA", 2026, "Q2")]),
    ("Meta FY2025 and Q3", [Need("META", 2025, "FY"), Need("META", 2025, "Q3")]),
    ("META Q3 FY2025 and META FY2025", [Need("META", 2025, "Q3"), Need("META", 2025, "FY")]),
    ("Duolingo 10K risks", [Need("DUOL", form="10-K")]),
    ("What changed in Google's latest 10-Q?", [Need("GOOGL", latest=True, form="10-Q")]),
])
def test_cli_phrasings(question, expected):
    assert p(question) == expected


@pytest.mark.parametrize("q,reason", [
    ("NVDA Q1 2026", "clarify"), ("META fiscal Q1", "clarify"),
    ("META calendar Q2 FY2025", "conflict"), ("META Q4 FY2025", "unsupported"),
    ("META FY2025 10-Q", "conflict"), ("META quarter ended 2025-02-30", "invalid"),
    ("META NVDA AVGO FY2025", "limit"), ("META FY2023 FY2024 FY2025", "limit"),
    ("Meta Q3 vs Google FY2025", "clarify"), ("Unknown FY2025", "issuer"),
    ("META FY2025 10-K/A", "unsupported"), ("Meta 2025 net income", "clarify"),
    ("META fiscal Q1 2025 10K", "conflict"), ("META 2025-9-30", "invalid"),
    ("Meta FY2025 vs NVDA", "clarify"), ("NVDA calendar Q2 2026", "clarify"),
    ("Meta latest FY2025", "conflict"), ("Meta Q3 FY25", "clarify"),
])
def test_refuse_ambiguous_or_invalid(q, reason):
    with pytest.raises(ValueError, match=reason):
        p(q)


@pytest.mark.parametrize("question,expected", [
    ("NVIDIA latest fiscal quarter", Need("NVDA", latest=True, form="10-Q")),
    ("META most recent fiscal year", Need("META", latest=True, form="10-K")),
    ("NVIDIA Q1 FY2027 with period end 2026-04-26", Need("NVDA", 2027, "Q1", "2026-04-26")),
    ("2026-04-26 (Q1 FY2027) for Nvidia", Need("NVDA", 2027, "Q1", "2026-04-26")),
])
def test_combine_constraints_in_any_order(question, expected):
    assert p(question) == [expected]


@pytest.mark.parametrize("question", [
    "Meta and XYZ FY2025", "Meta FY2025 versus XYZ FY2024", "META FY2024 vs FY25",
    "Meta Q5 FY2024", "Meta FY2024 and Q4", "Meta FY2024 and FY", "Meta FY2024 10-K 10-Q",
    "NVIDIA FY2027 Q1 vs Q2 2026", "META first quarter of 2025",
    "META Q3 FY2025 and NVDA Q1 FY2026 and META FY2025",
])
def test_do_not_drop_or_misbind_qualifiers(question):
    with pytest.raises(ValueError):
        p(question)


@pytest.mark.parametrize("question", [
    "What did Nvidia report in the first quarter of FY2027?",
    "Nvidia's first fiscal quarter of 2027",
    "NVDA Q1-FY2027", "NVDA FY2027-Q1",
    "What was NVIDIA's first quarter of fiscal year 2027 revenue?",
])
def test_quarter_label_must_not_be_read_as_the_annual_filing(question):
    assert p(question) == [Need("NVDA", 2027, "Q1")]


def test_shared_year_with_quarter_first():
    assert p("META Q3 FY2025 and full-year reported capex") == [
        Need("META", 2025, "Q3"), Need("META", 2025, "FY")
    ]
    assert p("Meta third quarter and full year FY2025 capex") == [
        Need("META", 2025, "Q3"), Need("META", 2025, "FY")
    ]


@pytest.mark.parametrize("question", [
    "META fourth fiscal quarter FY2025", "META 4th quarter of FY2025",
    "META Q12 FY2025", "XYZ and META FY2025", "META H1 FY2025",
    "META first half of FY2025", "META 10-Q for Q3 in 2025",
])
def test_unsupported_scope_does_not_degrade_to_annual_or_narrative(question):
    with pytest.raises(ValueError):
        p(question)


def test_latest_annual_and_quarterly_forms():
    assert p("Meta latest annual report") == [Need("META", latest=True, form="10-K")]
    assert p("Meta latest quarterly filing") == [Need("META", latest=True, form="10-Q")]


@pytest.mark.parametrize("question", [
    "Meta FY2025 compared to XYZ FY2024", "META FY2024 vs xyz FY2025",
    "META FY2024 compared with Acme Corp FY2025", "xyz FY2024 versus Meta FY2025",
    "Meta vs xyz FY2025", "Meta FY2024 vs FY2025 for XYZ", "Meta and xyz FY2025",
    "NVIDIA compared to Other Co.",
])
def test_unknown_comparison_issuer_does_not_inherit_known_ticker(question):
    with pytest.raises(ValueError, match="issuer|clarify"):
        p(question)


@pytest.mark.parametrize("question", [
    "Meta nine months ended on 2025-09-30", "Meta six-month period ending 2025-09-30",
    "META 6 months ended 2025-09-30", "META trailing twelve months FY2025",
    "Meta year-to-date net income Q3 FY2025", "Meta 9-month results for FY2025",
])
def test_unsupported_duration_cannot_become_quarter_or_year(question):
    with pytest.raises(ValueError, match="unsupported"):
        p(question)


@pytest.mark.parametrize("question,expected", [
    ("Meta FY2025 net income for Q3", Need("META", 2025, "Q3")),
    ("Meta Q3 net income in FY2025", Need("META", 2025, "Q3")),
    ("Meta FY2025 net income in the third quarter", Need("META", 2025, "Q3")),
    ("Meta year ended on 2025-09-30", Need("META", end="2025-09-30", form="10-K")),
    ("Meta quarter ending on 2025-09-30", Need("META", end="2025-09-30", form="10-Q")),
    ("Meta three months ended on 2025-09-30", Need("META", end="2025-09-30", form="10-Q")),
    ("Meta full year ended on 2025-09-30", Need("META", end="2025-09-30", form="10-K")),
])
def test_keep_fiscal_qualifiers_across_prepositions(question, expected):
    assert p(question) == [expected]


def test_coordinated_period_comparisons_still_work():
    assert p("Meta FY2025 compared to FY2024") == [
        Need("META", 2025, "FY"), Need("META", 2024, "FY")
    ]
    assert p("Meta FY2025 vs Q3") == [Need("META", 2025, "FY"), Need("META", 2025, "Q3")]
    assert p("Meta FY2025 compared with NVIDIA FY2024") == [
        Need("META", 2025, "FY"), Need("NVDA", 2024, "FY")
    ]


def test_period_list_before_issuer_and_qualified_comparison():
    assert p("Compare FY2024 and FY2025 for Meta") == [
        Need("META", 2024, "FY"), Need("META", 2025, "FY")
    ]
    assert p("META FY2024 for Q3 vs FY2025 for Q3") == [
        Need("META", 2024, "Q3"), Need("META", 2025, "Q3")
    ]


@pytest.mark.parametrize("question", [
    "Compare Meta FY2025 with xyz FY2024", "Compare Meta FY2025 to acme FY2024",
    "Meta three months in FY2025", "META FY2025 quarterly net income",
])
def test_comparison_and_duration_safety(question):
    with pytest.raises(ValueError):
        p(question)


@pytest.mark.parametrize("question", [
    "META and Apple Inc FY2025", "Apple Inc. and META FY2025",
    "Meta FY2025 and Sunrise Holdings LLC", "META and north coast FY2025",
    "META and Evergreen Partners FY2025", "META and Delta Corp. in FY2025",
])
def test_unknown_multiword_issuer_cannot_inherit_known_ticker(question):
    with pytest.raises(ValueError, match="issuer|clarify"):
        p(question)


def test_coordinated_aliases_and_period_shorthand_still_resolve():
    assert p("META and Alphabet Inc. FY2025") == [
        Need("META", 2025, "FY"), Need("GOOGL", 2025, "FY")
    ]
    assert p("Meta Q3 and for the full year 2025") == [
        Need("META", 2025, "Q3"), Need("META", 2025, "FY")
    ]


def test_shared_duration_on_bare_dates_and_standalone_fiscal_year():
    assert p("Meta latest reported fiscal year revenue") == [Need("META", latest=True, form="10-K")]
    assert p("Meta quarterly revenue for 2026-03-31 and 2025-12-31") == [
        Need("META", end="2026-03-31", form="10-Q"), Need("META", end="2025-12-31", form="10-Q")
    ]
    assert p("Meta quarter ended 2026-03-31 and year ended 2025-12-31") == [
        Need("META", end="2026-03-31", form="10-Q"), Need("META", end="2025-12-31", form="10-K")
    ]


def test_excluded_quarter_is_not_an_operand():
    assert p("NVDA Q3 FY2025 net income, excluding the first quarter") == [
        Need("NVDA", 2025, "Q3")
    ]


@pytest.mark.parametrize("question", [
    "NVDA FY2025 net income excluding the first quarter",
    "NVDA Q1 FY2025 net income excluding the first quarter",
    "NVDA revenue excluding the first quarter",
    "NVDA Q2 FY2025 revenue excluding Q3",
])
def test_ambiguous_quarter_exclusions_need_clarification(question):
    with pytest.raises(ValueError):
        p(question)
