"""Keyless visitors see the conditional 10-K analyses a keyed caller already cached.

Business / cybersecurity / legal / market-risk / income-statement / cash-flow
are planned only from raw text, which a keyless fetch skips. They are planned
as cache-only lookups instead: served on a hit, silently omitted on a miss
(the filing may not contain them) — never a ``needs_key`` placeholder.

Real temp SQLite for the analysis cache and the real retriever; EDGAR and the
LLM are faked at their boundaries (tests/sec_fakes.py).
"""

import pytest
from fastapi.testclient import TestClient

from api.main import app
from tests.conftest import byok_header, model_where
from tests.test_filings_endpoint import (
    _MOCK_TENK_METADATA,
    _no_keys,
    _stream_events,
    _tenk_filing,
    filings_env,  # noqa: F401  (a fixture)
)

SIX = ("business", "cybersecurity", "legal", "market_risk", "income_stmt", "cashflow")
SIX_STEPS = {f"10-K/{a}" for a in SIX}
_BASE = "/api/company/AAPL/filings"


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def edgar(filings_env):
    """A filer whose 10-K has every conditional section, and no 8-K."""
    del filings_env.edgar.filings["8-K"]
    return filings_env


def _keyed():
    return byok_header(model_where().provider)


def _tenk(resp):
    assert resp.status_code == 200
    return resp.json()["tenk"]


class TestAnonServedCachedSections:
    def test_json_serves_what_a_keyed_request_cached(self, client, edgar):
        llm = edgar.llm
        keyed = _tenk(client.get(_BASE, headers=_keyed()))
        assert set(SIX) <= set(keyed)
        calls = llm.calls

        edgar.report("10-K").reads.clear()
        with _no_keys():
            anon = _tenk(client.get(_BASE))

        for atype in SIX:
            assert anon[atype] == keyed[atype]
            assert anon[atype]["filing_reference"]["accession"] == _MOCK_TENK_METADATA["accession"]
        assert llm.calls == calls  # served from cache, nothing generated
        assert not edgar.report("10-K").reads  # still no raw extraction

    def test_stream_serves_what_a_keyed_request_cached(self, client, edgar):
        llm = edgar.llm
        keyed = {
            e["key"]: e["data"]
            for e in _stream_events(client, _BASE + "/stream", _keyed())
            if e.get("type") == "section"
        }
        assert set(SIX) <= set(keyed)
        calls = llm.calls

        with _no_keys():
            events = _stream_events(client, _BASE + "/stream")

        served = {e["key"]: e["data"] for e in events if e.get("type") == "section"}
        for atype in SIX:
            assert served[atype] == keyed[atype]
        cached_steps = {
            e["step"] for e in events if e.get("type") == "progress" and e["status"] == "cached"
        }
        assert SIX_STEPS <= cached_steps
        assert llm.calls == calls

    def test_sections_the_filing_lacks_stay_omitted(self, client, edgar):
        edgar.replace(_tenk_filing(conditional=True, omit=("Item 3",), cashflow_statement=False))
        _tenk(client.get(_BASE, headers=_keyed()))

        with _no_keys():
            anon = _tenk(client.get(_BASE))

        assert {"business", "cybersecurity", "market_risk", "income_stmt"} <= set(anon)
        assert "legal" not in anon
        assert "cashflow" not in anon


class TestAnonNothingCached:
    def test_json_omits_the_six(self, client, edgar):
        llm = edgar.llm
        with _no_keys():
            anon = _tenk(client.get(_BASE))
        assert not set(SIX) & set(anon)
        assert llm.calls == 0

    def test_stream_omits_the_six_and_emits_no_needs_key_for_them(self, client, edgar):
        llm = edgar.llm
        with _no_keys():
            events = _stream_events(client, _BASE + "/stream")

        progress = [e for e in events if e.get("type") == "progress"]
        assert not SIX_STEPS & {e["step"] for e in progress}
        assert not set(SIX) & {e["key"] for e in events if e.get("type") == "section"}
        # The core sections still report needs_key.
        assert ("10-K/risk_10k", "needs_key") in {(e["step"], e["status"]) for e in progress}
        assert llm.calls == 0
