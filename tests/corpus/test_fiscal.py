from dataclasses import replace
from hashlib import sha256

import pytest

from filingrag.ingestion.fiscal import parse_filing
from filingrag.phase_a.contracts import Filing


@pytest.fixture
def nvda():
    return Filing(
        "0001045810", "NVDA", "0001045810-26-000052", "10-Q",
        "https://www.sec.gov/example", "2026-05-25", "2026-04-26", None, None, "",
    )


@pytest.fixture
def html():
    return b"""<html xmlns:dei="http://xbrl.sec.gov/dei/2026"><body>
    <ix:header><ix:hidden>
      <ix:nonNumeric name="dei:DocumentType">10-Q</ix:nonNumeric>
      <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2027</ix:nonNumeric>
      <ix:nonNumeric name="DEI:documentFiscalPeriodFocus">Q1</ix:nonNumeric>
      <ix:nonNumeric name="dei:DocumentPeriodEndDate">April&#160;26, 2026</ix:nonNumeric>
      <ix:nonNumeric name="other:DocumentFiscalPeriodFocus">Q2</ix:nonNumeric>
      <ix:nonNumeric name="dei:DocumentFiscalPeriodFocus" xsi:nil="true"/>
    </ix:hidden></ix:header>
    <script>ignore()</script><style>.ignore{}</style><div style="display:none">ignore</div>
    <p>Caf\xc3\xa9 &amp; Co.</p>
    <table><tr><td>413</td><td>(<ix:nonFraction>7.50</ix:nonFraction>)</td></tr></table>
    </body></html>"""


@pytest.fixture
def conflicting_html(html):
    return html.replace(b"other:", b"dei:")


def test_fiscal_focus(nvda, html, conflicting_html):
    f, text, notes = parse_filing(nvda, html)
    assert (f.fy, f.fp, notes) == (2027, "Q1", [])
    assert b"413" in text and f.sha256 == sha256(text).hexdigest()
    assert b"(7.50)" in text and "Café & Co." in text.decode()
    assert b"ignore" not in text and b"2027" not in text and b"\r" not in text
    g, _, notes = parse_filing(nvda, conflicting_html)
    assert g.fp is None and notes
    h, _, notes = parse_filing(nvda, b"<p>Report</p>")
    assert h.fp is h.fy is None and notes


@pytest.mark.parametrize("old,new", [
    (b"10-Q", b"10-K"), (b"26, 2026", b"27, 2026"), (b"Q1", b"FY"),
    (b"2027", b"20XX"), (b"Q1", b"Q4"), (b"xbrl.sec.gov", b"example.org"),
])
def test_uncertain_focus(nvda, html, old, new):
    f, _, notes = parse_filing(nvda, html.replace(old, new))
    assert (f.fy is None or f.fp is None) and notes


def test_duplicate_values_and_namespace_alias(nvda, html):
    annual = html.replace(b"Q1", b"FY").replace(b"10-Q", b"10-K")
    annual = annual.replace(b"other:", b"dei:").replace(b"Q2", b"fy")
    annual = annual.lower().replace(b"dei:", b"alias:").replace(b"xmlns:dei", b"xmlns:alias")
    f, _, notes = parse_filing(replace(nvda, form="10-K"), annual)
    assert (f.fy, f.fp, notes) == (2027, "FY", [])


def test_empty_document(nvda):
    with pytest.raises(ValueError, match="empty"):
        parse_filing(nvda, b"<ix:header>hidden</ix:header>")
