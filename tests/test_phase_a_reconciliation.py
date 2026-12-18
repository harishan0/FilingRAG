import json

import pytest

from filingrag.phase_a.reconciliation import reconcile


ACCESSION = "0000000001-25-000003"
ROW = dict(accession=ACCESSION, source_id="fact:a", concept="NetIncomeLoss",
           metric="net_income", start="2024-01-01", end="2024-12-31",
           unit="USD", taxonomy="us-gaap", value="-1234560")
INLINE = """<ix:nonFraction id="detail" name="us-gaap:NetIncomeLoss" contextRef="annual"
          unitRef="money" scale="3" sign="-"><span>1,234.56</span></ix:nonFraction>"""


def archive(root, body, *facts):
    pin = {"filings": [{"accession": ACCESSION, "ticker": "TEST"}]}
    (root / "manifest.json").write_bytes(json.dumps(pin).encode())
    lines = [json.dumps({"parser": "facts-v1"}), *(json.dumps(fact) for fact in facts)]
    (root / "facts.jsonl").write_bytes("\n".join(lines).encode())
    (root / "originals").mkdir()
    page = f"""<html><body><ix:header><ix:resources>
      <xbrli:context id="annual"><xbrli:period>
        <xbrli:startDate>2024-01-01</xbrli:startDate>
        <xbrli:endDate>2024-12-31</xbrli:endDate>
      </xbrli:period></xbrli:context>
      <xbrli:unit id="money"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
    </ix:resources></ix:header>{body}</body></html>"""
    path = root / "originals" / f"{ACCESSION}.html"
    path.write_bytes(page.encode())
    return path


def test_exact_signed_amount_and_zero(tmp_path, capsys):
    zero = INLINE.replace("detail", "zero").replace("1,234.56", "—")
    signed = INLINE.replace("1,234.56", "1,\u00a0234.56")
    body = (f"<table><tr><td>Net income</td><td>{signed}</td></tr>"
            f"<tr><td>Zero</td><td>{zero}</td><td>{'x' * 150}</td></tr></table>")
    archive(tmp_path, body, ROW, dict(ROW, value="0", source_id="fact:b"))
    result = reconcile(tmp_path)
    assert result == {"checked": {"TEST|NetIncomeLoss|net_income": [
        [ACCESSION, "detail", "fact:a", "Net income 1, 234.56"],
        [ACCESSION, "zero", "fact:b", ("Zero — " + "x" * 150)[:112]],
    ]}, "missing": []}
    assert reconcile(tmp_path) == result
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("before,after", [
    ("2024-01-01", "2024-04-01"),
    ("2024-12-31", "2023-12-31"),
    ("<xbrli:period>", "<xbrli:segment>product</xbrli:segment><xbrli:period>"),
    ("iso4217:USD", "iso4217:CAD"),
    ('unitRef="money"', 'unitRef="other"'),
    ("us-gaap:NetIncomeLoss", "issuer:NetIncomeLoss"),
    ('sign="-"', ""),
    ('scale="3"', 'scale="2"'),
    ("1,234.56", "1,234.561"),
    ("1,234.56", "n/a"),
    ("<tr>", "<div>"),
])
def test_reject_unconfirmed_observations(tmp_path, before, after):
    path = archive(tmp_path, f"<table><tr><td>{INLINE}</td></tr></table>", ROW)
    path.write_bytes(path.read_bytes().replace(before.encode(), after.encode()))
    assert reconcile(tmp_path) == {"checked": {}, "missing": ["fact:a"]}
