from types import SimpleNamespace

import httpx
import pytest


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Example Test test@example.org")
    times = []
    clock = [0.0]
    client_type = httpx.Client

    def setup(handler):
        from filingrag.ingestion import history

        def send(request):
            times.append(clock[0])
            assert request.headers["User-Agent"] == "Example Test test@example.org"
            return handler(request)

        def sleep(delay):
            clock[0] += delay

        fake = httpx.MockTransport(send)
        monkeypatch.setattr(history, "sleep", sleep)
        monkeypatch.setattr(history, "monotonic", lambda: clock[0])
        monkeypatch.setattr(httpx, "Client", lambda **kw: client_type(transport=fake, **kw))
        return times

    return setup


def columns(*rows):
    keys = ("accessionNumber", "form", "filingDate", "reportDate", "primaryDocument")
    return {k: [row[i] for row in rows] for i, k in enumerate(keys)}


def document(num=1, form="10-Q", filed="2026-06-30", name="nvda.htm"):
    return f"0001045810-26-{num:06d}", form, filed, "2026-04-26", name


@pytest.fixture
def sec(tmp_path, transport):
    from filingrag.ingestion.history import SecClient

    latest = columns(
        document(), document(2, filed="2026-07-01"), document(3, "10-Q/A"),
        document(4, "20-F"), document(5, "10-K/A"), document(6, "8-K"),
    )
    history = columns(
        document(), document(7, "10-K", "2021-07-01"), document(8, "10-Q", "2021-06-30"),
    )
    pages = [{"name": "page.json"}, {"name": "old.json", "filingTo": "2021-06-30"}]

    def handler(request):
        if request.url.path == "/submissions/CIK0001045810.json":
            return httpx.Response(200, json={
                "cik": "0001045810", "filings": {"recent": latest, "files": pages},
            })
        assert request.url.path == "/submissions/page.json"
        return httpx.Response(200, json=history)

    times = transport(handler)
    with SecClient(tmp_path, offline=False) as client:
        yield SimpleNamespace(client=client, times=times, page=history)


@pytest.fixture
def conflicting_sec(sec):
    sec.page["primaryDocument"][0] = "changed.htm"
    return sec


@pytest.fixture
def retry(tmp_path, transport):
    from filingrag.ingestion.history import SecClient

    def handler(request):
        if len(times) == 1:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(429 if len(times) == 2 else 200, content=b"ok")

    times = transport(handler)
    (tmp_path / "test.json.part").write_bytes(b"partial")
    with SecClient(tmp_path, offline=False) as client:
        yield client, "https://data.sec.gov/test.json", "test.json", times


@pytest.fixture
def mock_sec(transport):
    state = SimpleNamespace(incident=None, requests=[])

    def handler(request):
        path = request.url.path
        state.requests.append(path)
        if path.startswith("/submissions/"):
            cik = path.split("CIK")[1][:10]
            name = "" if state.incident == "link" else "nvda.htm"
            rows = [document(name=name)] if cik == "0001045810" else []
            return httpx.Response(200, json={
                "cik": cik, "filings": {"recent": columns(*rows), "files": []},
            })
        if path.startswith("/api/xbrl/companyfacts/"):
            cik = int(path.split("CIK")[1][:10])
            if cik == 1045810 and state.incident == "fact":
                cik = 123
            if cik == 1045810 and state.incident == "retry":
                return httpx.Response(503)
            return httpx.Response(200, json={"cik": cik, "facts": {}})
        assert path == "/Archives/edgar/data/1045810/000104581026000001/nvda.htm"
        if state.incident == "invalid":
            return httpx.Response(200, content=b"service unavailable")
        if state.incident == "blocked":
            return httpx.Response(200, content=b"<html><title>Access Denied</title>Denied</html>")
        if state.incident in {"404", "503"}:
            return httpx.Response(int(state.incident))
        return httpx.Response(200, content=b"""<html><ix:header>
        <ix:nonNumeric name="dei:DocumentType">10-Q</ix:nonNumeric>
        <ix:nonNumeric name="dei:DocumentPeriodEndDate">2026-04-26</ix:nonNumeric>
        <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2027</ix:nonNumeric>
        <ix:nonNumeric name="dei:DocumentFiscalPeriodFocus">Q1</ix:nonNumeric>
        </ix:header><p>Annual evidence</p></html>""")

    transport(handler)
    return state


@pytest.fixture
def broken_sec(mock_sec):
    def inject(incident):
        mock_sec.incident = incident

    return inject
