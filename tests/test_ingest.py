from __future__ import annotations

import json

import httpx
import pandas as pd
import pytest

from paper_triage.config import Config
from paper_triage.ingest.oai import Harvester, PoliteClient
from paper_triage.ingest.parse import OAIError, clean_text, parse_page

from .conftest import FIXTURES


def read(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def test_parse_page_keeps_model_fields_only() -> None:
    page = parse_page(read("oai_page1.xml"))
    assert [r["paper_id"] for r in page.records] == ["2612.00001", "2612.00003"]
    assert page.deleted == 1
    assert page.resumption_token == "token-page-2"
    assert page.complete_list_size == 3
    first = page.records[0]
    assert first["primary_category"] == "cs.LG"
    assert first["categories"] == "cs.LG stat.ML"
    assert first["title"] == "A Toy Study of Gradient Descent"
    # No personal data: authors and comments are not stored, e-mails are masked.
    assert "authors" not in first and "comments" not in first
    assert "ada@example.org" not in str(first["abstract"])
    assert "[email]" in str(first["abstract"])


def test_last_page_has_no_token() -> None:
    page = parse_page(read("oai_page2.xml"))
    assert page.resumption_token is None
    assert len(page.records) == 1


def test_no_records_match_is_empty_page() -> None:
    assert parse_page(read("oai_empty.xml")).records == []


def test_protocol_error_raises() -> None:
    with pytest.raises(OAIError) as err:
        parse_page(read("oai_error.xml"))
    assert err.value.code == "badResumptionToken"


def test_clean_text() -> None:
    assert clean_text("  a\n  b  x@y.cz ") == "a b [email]"


def make_harvester(cfg: Config, handler: httpx.MockTransport) -> Harvester:
    client = PoliteClient(0, 5, 3, "test-agent", transport=handler, sleep=lambda _s: None)
    return Harvester(cfg, client)


def test_harvest_two_pages_and_high_water_mark(cfg: Config) -> None:
    seen: list[dict[str, str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        body = read("oai_page2.xml") if "resumptionToken" in params else read("oai_page1.xml")
        return httpx.Response(200, content=body)

    result = make_harvester(cfg, httpx.MockTransport(handle)).run()
    assert result.complete and result.pages == 2 and result.records == 3
    assert seen[0]["from"] == cfg.ingest.start_date and seen[0]["set"] == "cs"
    assert seen[1] == {"verb": "ListRecords", "resumptionToken": "token-page-2"}
    state = json.loads((cfg.raw_dir / "oai" / "state.json").read_text())
    assert state["last_datestamp"] == "2026-12-22"
    assert state["in_progress"] is None
    frames = [pd.read_parquet(p) for p in sorted((cfg.interim_dir / "papers").glob("*.parquet"))]
    assert sum(len(f) for f in frames) == 3
    assert len(list((cfg.raw_dir / "oai" / result.harvest_id).glob("*.xml.gz"))) == 2


def test_interrupted_harvest_resumes_from_token(cfg: Config) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        body = read("oai_page2.xml") if "resumptionToken" in params else read("oai_page1.xml")
        return httpx.Response(200, content=body)

    first = make_harvester(cfg, httpx.MockTransport(handle)).run(max_pages=1)
    assert not first.complete
    tokens: list[str] = []

    def handle2(request: httpx.Request) -> httpx.Response:
        tokens.append(dict(request.url.params).get("resumptionToken", ""))
        return httpx.Response(200, content=read("oai_page2.xml"))

    second = make_harvester(cfg, httpx.MockTransport(handle2)).run()
    assert second.complete and second.harvest_id == first.harvest_id
    assert tokens == ["token-page-2"]


def test_expired_token_restarts_from_same_date(cfg: Config) -> None:
    calls: list[dict[str, str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        if "resumptionToken" in params and len(calls) == 2:
            return httpx.Response(200, content=read("oai_error.xml"))
        if "resumptionToken" in params:
            return httpx.Response(200, content=read("oai_page2.xml"))
        return httpx.Response(200, content=read("oai_page1.xml"))

    result = make_harvester(cfg, httpx.MockTransport(handle)).run()
    assert result.complete
    assert "from" in calls[2]  # restarted without the expired token


def test_retry_after_is_honoured() -> None:
    sleeps: list[float] = []
    attempts = {"n": 0}

    def handle(_request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(503, headers={"Retry-After": "7"})
        return httpx.Response(200, content=b"ok")

    client = PoliteClient(0, 5, 3, "t", transport=httpx.MockTransport(handle), sleep=sleeps.append)
    assert client.get("https://example.test/oai", {}) == b"ok"
    assert 7.0 in sleeps
