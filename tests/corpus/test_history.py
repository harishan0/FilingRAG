import httpx
import pytest

from filingrag.ingestion.history import SecClient, submissions


def test_history(sec):
    rows = submissions(sec.client, "NVDA", "0001045810")
    assert sorted(f.filed for f in rows) == ["2021-07-01", "2026-06-30"]
    assert {f.form for f in rows} == {"10-K", "10-Q"}
    assert rows[0].end == "2026-04-26" and rows[0].fp is rows[0].fy is None
    assert rows[0].url == "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000001/nvda.htm"
    assert sec.times[1] - sec.times[0] >= 0.2


def test_resume(retry):
    client, url, target, times = retry
    assert client.get(url, target) == client.get(url, target) == b"ok"
    assert len(times) == 3 and times[1] - times[0] >= 1
    assert times[2] - times[1] >= 2


def test_overlap(conflicting_sec):
    with pytest.raises(ValueError, match="accession"):
        submissions(conflicting_sec.client, "NVDA", "0001045810")


def test_column_length(sec):
    sec.page["reportDate"].pop()
    with pytest.raises(ValueError, match="column"):
        submissions(sec.client, "NVDA", "0001045810")


def test_offline_and_digest(tmp_path, retry, monkeypatch):
    client, url, target, times = retry
    client.get(url, target)
    monkeypatch.delenv("SEC_USER_AGENT")
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        SecClient(tmp_path, offline=False)
    with SecClient(tmp_path, offline=True) as local:
        assert local.get(url, target) == b"ok"
        with pytest.raises(ValueError, match="miss"):
            local.get(url, "miss.json")
        with pytest.raises(ValueError, match="URL"):
            local.get(url + "x", target)
        (tmp_path / target).write_bytes(b"damaged")
        with pytest.raises(ValueError, match="digest"):
            local.get(url, target)
    assert len(times) == 3


@pytest.mark.parametrize("target", ["../bad", "path/../bad", "/tmp/x", "C:/bad", r"..\bad"])
def test_traversal(retry, target):
    client, url, _, times = retry
    with pytest.raises(ValueError):
        client.get(url, target)
    assert not times


@pytest.mark.parametrize("field,changed", [("form", "10-Q/A"), ("filingDate", "2026-07-01")])
def test_overlap_checks_eligibility_before_excluding(sec, field, changed):
    sec.page[field][0] = changed
    with pytest.raises(ValueError, match="conflicting accession"):
        submissions(sec.client, "NVDA", "0001045810")


@pytest.mark.parametrize("page", ["CIK0001045810.json", "older.json"])
@pytest.mark.parametrize("problem", ["json", "cik", "columns"])
def test_retry_only_invalid_submission_page(tmp_path, transport, page, problem):
    cik = "0001045810"
    index = f"CIK{cik}.json"
    requests = []

    def handler(request):
        name = request.url.path.rsplit("/", 1)[-1]
        requests.append(name)
        invalid = name == page and requests.count(page) == 1
        if invalid and problem == "json":
            return httpx.Response(200, content=b"not JSON")
        data = {
            "accessionNumber": ["0001045810-26-000001"],
            "form": ["10-Q"],
            "filingDate": ["2026-06-30"],
            "reportDate": ["2026-04-26"],
            "primaryDocument": [] if invalid and problem == "columns" else ["nvda.htm"],
        }
        if name == index:
            files = [{"name": "previous.json"}, {"name": "older.json"}]
            data = {"cik": cik, "filings": {"recent": data, "files": files}}
        if invalid and problem == "cik":
            data["cik"] = "0000000001"
        return httpx.Response(200, json=data)

    transport(handler)
    with SecClient(tmp_path, offline=False) as client, pytest.raises(ValueError):
        submissions(client, "NVDA", cik)
    with SecClient(tmp_path, offline=False) as client:
        row, = submissions(client, "NVDA", cik)
    assert row.accession == "0001045810-26-000001"
    assert sorted(requests) == sorted([index, "previous.json", "older.json", page])
