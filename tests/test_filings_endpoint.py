"""Tests for the /api/company/{ticker}/filings endpoint.

Runs the real retriever, analysis cache and SECDocumentProcessor against an
in-memory EDGAR and a fake chat model at the `create_llm` boundary
(tests/sec_fakes.py), with a real temp SQLite DB. The endpoint's sharing of
the analysis cache and freshness check with chat is covered in
tests/test_analysis_cache.py.
"""

import asyncio
import json
from dataclasses import dataclass
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api.db as db_module
from api.main import app
from tests.conftest import llm_usage, model_where, models_where
from tests.sec_fakes import CountingChatModel, FakeEdgar, eightk, tenk, tenq
from tests.test_dependencies import (  # noqa: F401  (clerk_env / rsa_keypair are fixtures)
    TEST_SUB,
    _make_token,
    clerk_env,
    rsa_keypair,
)


@pytest.fixture
def client():
    return TestClient(app)


# ── Shared mock data ───────────────────────────────────────────────────────

_MOCK_TENK_METADATA = {
    "form": "10-K",
    "cik": "320193",
    "accession": "0000320193-24-000123",
    "filing_date": "2025-11-01",
    "period_of_report": "2025-09-30",
    "company_name": "APPLE INC",
}

_MOCK_TENQ_METADATA = {
    "form": "10-Q",
    "cik": "320193",
    "accession": "0000320193-25-000456",
    "filing_date": "2026-02-01",
    "period_of_report": "2025-12-31",
    "company_name": "APPLE INC",
}

_MOCK_8K_METADATA = {
    "form": "8-K",
    "cik": "320193",
    "accession": "0000320193-26-000789",
    "filing_date": "2026-01-30",
    "period_of_report": "2026-01-30",
    "company_name": "APPLE INC",
}

_MOCK_RISK_ANALYSIS = {
    "summary": "Key risks include supply chain and regulation.",
    "key_risks": ["Supply chain disruption", "Regulatory changes"],
    "risk_categories": {"Operational": ["Supply chain"]},
    "sentiment_score": -3.0,
    "sentiment_analysis": "Moderately negative risk profile.",
    "form_type": "10-K",
    "filing_metadata": _MOCK_TENK_METADATA,
    "comparison": None,
}


# ── Fixture: in-memory EDGAR + real temp DB, LLM faked at its boundary ─────

# The cache key's form for each analysis type a planned section can have.
_CACHE_FORM = {
    "risk_10k": "10-K", "mda_10k": "10-K", "balance": "10-K", "business": "10-K",
    "cybersecurity": "10-K", "legal": "10-K", "market_risk": "10-K",
    "income_stmt": "10-K", "cashflow": "10-K",
    "risk_10q": "10-Q", "mda_10q": "10-Q",
    "earnings": "8-K", "event": "8-K",
}
_ACCESSION = {
    "10-K": _MOCK_TENK_METADATA["accession"],
    "10-Q": _MOCK_TENQ_METADATA["accession"],
    "8-K": _MOCK_8K_METADATA["accession"],
}
_EVERYTHING = set(_CACHE_FORM)


@dataclass
class FilingsEnv:
    """A filer in an in-memory EDGAR (`edgar`, newest-first per form), the fake
    chat model analyses run on (`llm`), and the real analysis cache."""

    edgar: FakeEdgar
    llm: CountingChatModel

    def report(self, form):
        """The edgartools-shaped report the latest `form` filing parses into."""
        return self.edgar.filings[form][0].report

    def cache(self, analyses, payload=None, ticker="AAPL"):
        """Put an analysis in the real cache for each type in `analyses`,
        keyed by the latest filing of its form."""
        text = json.dumps(payload if payload is not None else _MOCK_RISK_ANALYSIS)
        for atype in analyses:
            form = _CACHE_FORM[atype]
            asyncio.run(db_module.save_filing_analysis(ticker, form, _ACCESSION[form], atype, text))

    def cached(self, ticker="AAPL"):
        """The analysis types currently in the real cache."""
        return {
            atype for atype, form in _CACHE_FORM.items()
            if asyncio.run(db_module.get_filing_analysis(ticker, form, _ACCESSION[form], atype))
        }

    def replace(self, filing):
        """Make `filing` the only one of its form."""
        self.edgar.filings[filing.form] = [filing]


def _tenk_filing(**kwargs):
    return tenk(
        _ACCESSION["10-K"], _MOCK_TENK_METADATA["filing_date"], "10-K risk: supply chain.", **kwargs
    )


def _event_8k(item_text="Departure of CEO; appointment of interim CEO."):
    return eightk(_ACCESSION["8-K"], _MOCK_8K_METADATA["filing_date"], earnings=False, item_text=item_text)


@pytest.fixture
def filings_env(temp_db, monkeypatch):
    """A filer with every section (10-K with the conditional ones, 10-Q, an
    earnings 8-K), an empty cache, and `create_llm` returning a fake chat
    model that answers every analysis the real processor asks."""
    monkeypatch.delenv("FILING_FRESHNESS_TTL_SECONDS", raising=False)
    edgar = FakeEdgar()
    edgar.publish(_tenk_filing(conditional=True))
    edgar.publish(tenq(
        _ACCESSION["10-Q"], _MOCK_TENQ_METADATA["filing_date"], "10-Q risk: new tariffs.",
    ))
    edgar.publish(eightk(_ACCESSION["8-K"], _MOCK_8K_METADATA["filing_date"], earnings=True))
    edgar.install(monkeypatch)

    llm = CountingChatModel()
    monkeypatch.setattr("agents.llm_factory.create_llm", lambda *a, **k: llm)
    return FilingsEnv(edgar, llm)


# ── Happy path ─────────────────────────────────────────────────────────────


class TestFilingsEndpointSuccess:
    def test_returns_200_with_all_sections(self, client, filings_env):
        resp = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "AAPL"
        assert "tenk" in data
        assert "tenq" in data
        assert "eightk" in data

    def test_tenk_has_all_analysis_types(self, client, filings_env):
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        tenk = data["tenk"]
        assert "metadata" in tenk
        assert "risk_10k" in tenk
        assert "mda_10k" in tenk
        assert "balance" in tenk
        assert tenk["risk_10k"]["key_risks"] == ["Supply chain"]

    def test_every_section_gets_its_own_analysis(self, client, filings_env):
        """Each planned section runs the processor's analysis for its type: a
        section dispatched to another type's prompt would lack its field."""
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        served = {**data["tenk"], **{f"{k}@10q": v for k, v in data["tenq"].items()}}
        expected_field = {
            "risk_10k": "key_risks", "mda_10k": "future_outlook", "balance": "liquidity_analysis",
            "business": "business_segments", "cybersecurity": "governance_overview",
            "legal": "key_cases", "market_risk": "key_exposures",
            "income_stmt": "revenue_analysis", "cashflow": "operating_cash_flow_analysis",
            "risk_10q@10q": "key_risks", "mda_10q@10q": "future_outlook",
        }
        for key, field in expected_field.items():
            assert field in served[key], key
        assert "beats_misses" in data["eightk"]["analysis"]
        assert filings_env.llm.calls == len(expected_field) + 1

    def test_earnings_section_when_present(self, client, filings_env):
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        eightk = data["eightk"]
        assert eightk["kind"] == "earnings"
        assert "analysis" in eightk
        assert eightk["analysis"]["beats_misses"] == ["Beat"]

    def test_each_analysis_cites_its_filing(self, client, filings_env):
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        for section, key, meta in [
            ("tenk", "risk_10k", _MOCK_TENK_METADATA),
            ("tenq", "mda_10q", _MOCK_TENQ_METADATA),
        ]:
            ref = data[section][key]["filing_reference"]
            assert ref["accession"] == meta["accession"]
            assert ref["filing_date"] == meta["filing_date"]
            assert ref["analyzed_at"]
        assert data["eightk"]["analysis"]["filing_reference"]["accession"] == _MOCK_8K_METADATA["accession"]

    def test_edgar_url_construction(self, client, filings_env):
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        edgar_url = data["tenk"]["metadata"]["edgar_url"]
        assert "sec.gov/Archives/edgar/data/320193/" in edgar_url
        # Accession number hyphens should be stripped in the URL
        assert "-" not in edgar_url.split("/data/320193/")[1]


# ── DB caching ─────────────────────────────────────────────────────────────


class TestFilingsCaching:
    def test_cache_miss_calls_llm_and_saves(self, client, filings_env):
        """On cache miss, LLM analysis should run and result saved to DB."""
        client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        )
        # every analysis type was saved to the cache
        assert {"risk_10k", "mda_10k", "balance", "earnings"} <= filings_env.cached()

    def test_cache_hit_skips_llm(self, client, filings_env):
        """On cache hit, should return from DB without calling LLM."""
        filings_env.cache(_EVERYTHING)
        resp = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        )
        assert resp.status_code == 200
        assert filings_env.llm.calls == 0  # everything is cached


# ── No earnings ────────────────────────────────────────────────────────────


class TestFilings8K:
    def test_no_eightk_when_overview_not_found(self, client, filings_env):
        del filings_env.edgar.filings["8-K"]
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        assert data["eightk"]["kind"] == "none"
        assert "reason" in data["eightk"]

    def test_material_event_when_non_earnings_eightk(self, client, filings_env):
        """Non-earnings 8-K (e.g. leadership change) should route to event analyzer."""
        filings_env.replace(_event_8k())
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        assert data["eightk"]["kind"] == "event"
        assert "impact_assessment" in data["eightk"]["analysis"]
        # The event analysis ran, the earnings analysis did not.
        analyses = filings_env.llm.analyses
        assert analyses.count("impact_assessment") == 1
        assert "beats_misses" not in analyses

    def test_event_not_analyzed_when_item_extraction_fails(self, client, filings_env):
        """Item text failed to extract. edgartools' overview context is always
        metadata (form, filed date, item titles), never event narrative, so it
        is not real input — nothing is analysed or cached."""
        filings_env.replace(_event_8k(item_text=""))
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        assert data["eightk"]["kind"] == "none"
        assert "could not be extracted" in data["eightk"]["reason"]
        assert "impact_assessment" not in filings_env.llm.analyses
        assert "event" not in filings_env.cached()

    def test_cached_event_served_when_item_extraction_fails(self, client, filings_env):
        """A failed re-extraction must not hide an analysis that is already cached."""
        filings_env.replace(_event_8k(item_text=""))
        filings_env.cache(_EVERYTHING - {"event"})
        filings_env.cache({"event"}, {"event_type": "Leadership Change"})
        data = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        assert data["eightk"]["kind"] == "event"
        assert data["eightk"]["analysis"]["event_type"] == "Leadership Change"
        assert filings_env.llm.calls == 0


# ── Error cases ────────────────────────────────────────────────────────────


class TestFilingsEndpointErrors:
    def test_invalid_ticker_returns_422(self, client):
        resp = client.get("/api/company/INVALID!!!/filings")
        assert resp.status_code == 422


# ── Anonymous access (Browse-only + BYOK) ──────────────────────────────────


class TestFilingsAnonAccess:
    """Cached analyses are public for discoverability; generating a fresh
    analysis on cache miss needs a key (BYOK, or operator key signed-in)."""

    def test_anon_with_byok_key_generates(self, client, filings_env):
        # No user_id, but a BYOK key → fresh analysis runs on cache miss.
        resp = client.get(
            "/api/company/AAPL/filings",
            headers={"X-Google-Api-Key": "byok-key"},
        )
        assert resp.status_code == 200
        assert "risk_10k" in resp.json()["tenk"]

    def test_anon_no_key_serves_cache(self, client, filings_env):
        # No user_id, no key, everything cached → public read, no LLM call.
        filings_env.cache(_EVERYTHING)
        with patch.dict("os.environ", {}, clear=True):
            with patch("api.dependencies.os.getenv", return_value=None):
                resp = client.get("/api/company/AAPL/filings")
        assert resp.status_code == 200
        assert resp.json()["tenk"]["risk_10k"]["summary"] == _MOCK_RISK_ANALYSIS["summary"]
        assert filings_env.llm.calls == 0

    def test_keyless_cache_miss_skips_llm(self, client, filings_env):
        # Keyless caller + cache miss → 200, but no analysis generated and no
        # LLM call. Holds whether anonymous or signed-in without a key.
        with patch.dict("os.environ", {}, clear=True):
            with patch("api.dependencies.os.getenv", return_value=None):
                resp = client.get(
                    "/api/company/AAPL/filings",
                    headers={"X-User-Id": "user_testfilings"},
                )
        assert resp.status_code == 200
        assert "risk_10k" not in resp.json().get("tenk", {})
        assert filings_env.llm.calls == 0


# ── Rate limiting ─────────────────────────────────────────────────────────


class TestFilingsRateLimit:
    def test_filings_rate_limited_after_10_calls(self, client, filings_env):
        """11th request from the same caller within an hour returns 429."""
        headers = {"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"}
        for _ in range(10):
            resp = client.get("/api/company/AAPL/filings", headers=headers)
            assert resp.status_code == 200
        resp = client.get("/api/company/AAPL/filings", headers=headers)
        assert resp.status_code == 429
        assert "rate limit" in resp.json()["detail"].lower()


# ── Partial data ───────────────────────────────────────────────────────────


class TestFilingsPartialData:
    def test_no_tenk_returns_without_tenk_section(self, client, filings_env):
        """Companies without a 10-K or 20-F (e.g., new IPOs) should still return."""
        del filings_env.edgar.filings["10-K"]
        data = client.get(
            "/api/company/NEWIPO/filings",
            headers={"X-Google-Api-Key": "test-key", "X-User-Id": "user_testfilings"},
        ).json()
        assert "tenk" not in data
        # 10-Q and earnings should still be present
        assert "tenq" in data


# ── Daily LLM budget (operator-paid only) ─────────────────────────────────


class TestFilingsLLMBudget:
    """The daily budget gate fires when the request's provider key comes from
    server env (operator pays). BYOK requests bypass it."""

    def test_byok_bypasses_budget(self, client, filings_env, temp_db, monkeypatch):
        """Header-supplied key (BYOK) is not charged against the operator's budget."""
        from api import llm_concurrency
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 1)
        headers = {"X-Google-Api-Key": "user-key", "X-User-Id": "user_byoktest"}
        # Five calls all succeed — the 1-call budget would have blocked all
        # but the first if BYOK weren't bypassing.
        for _ in range(5):
            resp = client.get("/api/company/AAPL/filings", headers=headers)
            assert resp.status_code == 200
        assert llm_usage("user_byoktest") == 0

    def test_env_key_subject_to_budget(self, client, filings_env, temp_db, monkeypatch):
        """When the key resolves from env (no header), the daily budget applies:
        a request generates sections until the budget is spent and lists the
        rest in `budget_exceeded`; the next one has every uncached section
        still refused."""
        from api import llm_concurrency
        _core_only(filings_env)  # 6 sections: 10-K x3, 10-Q x2, 8-K
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 2)
        headers = {"X-User-Id": "user_envbudget"}

        resp = client.get("/api/company/AAPL/filings", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        served = [k for s in ("tenk", "tenq") for k in body[s] if k != "metadata"]
        served += ["8-K"] if "analysis" in body["eightk"] else []
        assert len(served) == 2
        assert len(body["budget_exceeded"]) == 4
        assert filings_env.llm.calls == 2
        assert llm_usage("user_envbudget") == 2

        # The two sections generated above are cached now; the other four are
        # still refused, and nothing more is generated or charged.
        resp = client.get("/api/company/AAPL/filings", headers=headers)
        assert resp.status_code == 200
        assert len(resp.json()["budget_exceeded"]) == 4
        assert filings_env.llm.calls == 2
        assert llm_usage("user_envbudget") == 2

    def test_stream_stops_generating_when_budget_runs_out(
        self, client, filings_env, temp_db, monkeypatch
    ):
        """Sections past the budget are refused with their own status; the
        ones generated before it ran out still stream, and the stream completes."""
        from api import llm_concurrency
        _core_only(filings_env)  # 6 sections
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 2)

        events = _stream_events(
            client, "/api/company/AAPL/filings/stream", {"X-User-Id": "user_streambudget"}
        )
        refused = [e for e in events if e.get("status") == "budget_exceeded"]
        assert len(_generated(events)) == 2
        assert len([e for e in events if e.get("type") == "section"]) == 2
        assert len(refused) == 4
        assert all("budget" in e["message"].lower() for e in refused)
        assert events[-1]["type"] == "complete"
        assert llm_usage("user_streambudget") == 2

    def test_stream_over_budget_refuses_each_uncached_section(
        self, client, filings_env, temp_db, monkeypatch
    ):
        from api import llm_concurrency
        _core_only(filings_env)
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 1)
        asyncio.run(db_module.increment_llm_usage("user_streamover"))

        events = _stream_events(
            client, "/api/company/AAPL/filings/stream", {"X-User-Id": "user_streamover"}
        )
        refused = [e for e in events if e.get("status") == "budget_exceeded"]
        assert len(refused) == 6
        assert {e["message"] for e in refused} == {llm_concurrency.BUDGET_REACHED}
        assert events[-1]["type"] == "complete"
        assert filings_env.llm.calls == 0
        assert llm_usage("user_streamover") == 1


# ── #10/#11: spent budget serves cached sections, reports refused ones ─────


def _spent_budget(deps, monkeypatch, user_id):
    """Operator-paid caller whose daily budget is already spent."""
    from api import llm_concurrency
    _core_only(deps)  # risk/mda/balance 10-K, risk/mda 10-Q, 8-K earnings
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 1)
    asyncio.run(db_module.increment_llm_usage(user_id))


_UNCACHED_STEPS = {"10-K/balance", "10-Q/risk_10q", "10-Q/mda_10q", "8-K/earnings"}


class TestSpentBudgetServesCache:
    def test_stream_serves_cached_sections_and_refuses_the_rest(
        self, client, filings_env, temp_db, monkeypatch
    ):
        _spent_budget(filings_env, monkeypatch, "user_spentstream")
        _cached_only(filings_env, {"risk_10k", "mda_10k"})

        events = _stream_events(
            client, "/api/company/AAPL/filings/stream", {"X-User-Id": "user_spentstream"}
        )
        sections = {e["key"] for e in events if e.get("type") == "section"}
        refused = {e["step"] for e in events if e.get("status") == "budget_exceeded"}
        assert sections == {"risk_10k", "mda_10k"}
        assert refused == _UNCACHED_STEPS
        assert events[-1]["type"] == "complete"
        assert filings_env.llm.calls == 0
        assert llm_usage("user_spentstream") == 1

    def test_json_serves_cached_sections_and_lists_refused_ones(
        self, client, filings_env, temp_db, monkeypatch
    ):
        _spent_budget(filings_env, monkeypatch, "user_spentjson")
        _cached_only(filings_env, {"risk_10k", "mda_10k"})

        resp = client.get("/api/company/AAPL/filings", headers={"X-User-Id": "user_spentjson"})
        assert resp.status_code == 200
        body = resp.json()
        assert set(body["tenk"]) == {"metadata", "risk_10k", "mda_10k"}
        assert set(body["budget_exceeded"]) == _UNCACHED_STEPS
        assert llm_usage("user_spentjson") == 1

    def test_json_refused_eightk_reports_the_budget_not_missing_data(
        self, client, filings_env, temp_db, monkeypatch
    ):
        _spent_budget(filings_env, monkeypatch, "user_spent8k")

        body = client.get(
            "/api/company/AAPL/filings", headers={"X-User-Id": "user_spent8k"}
        ).json()
        from api import llm_concurrency
        eightk = body["eightk"]
        assert eightk["kind"] == "earnings"
        assert eightk["reason"] == llm_concurrency.BUDGET_REACHED
        assert eightk["metadata"]["accession"] == _MOCK_8K_METADATA["accession"]
        assert "analysis" not in eightk

    def test_json_lists_nothing_when_nothing_was_refused(self, client, filings_env):
        _core_only(filings_env)
        body = client.get("/api/company/AAPL/filings", headers=_KEYED).json()
        assert body["budget_exceeded"] == []


def _spent_global_budget(deps, monkeypatch):
    """Operator-paid caller under their own budget, with everyone's spent."""
    from api import llm_concurrency
    _core_only(deps)
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    monkeypatch.setattr(llm_concurrency, "LLM_GLOBAL_DAILY_BUDGET", 3)
    asyncio.run(db_module.increment_llm_usage(llm_concurrency.OPERATOR_GLOBAL_USAGE_KEY, 3))


class TestSpentGlobalBudget:
    def test_json_refuses_uncached_sections_with_the_global_message(
        self, client, filings_env, temp_db, monkeypatch
    ):
        from api import llm_concurrency
        _spent_global_budget(filings_env, monkeypatch)
        _cached_only(filings_env, {"risk_10k", "mda_10k"})

        body = client.get("/api/company/AAPL/filings", headers={"X-User-Id": "user_globaljson"}).json()
        assert set(body["tenk"]) == {"metadata", "risk_10k", "mda_10k"}
        assert set(body["budget_exceeded"]) == _UNCACHED_STEPS
        assert body["eightk"]["reason"] == llm_concurrency.GLOBAL_BUDGET_REACHED
        assert filings_env.llm.calls == 0
        assert llm_usage("user_globaljson") == 0

    def test_stream_refuses_uncached_sections_with_the_global_message(
        self, client, filings_env, temp_db, monkeypatch
    ):
        from api import llm_concurrency
        _spent_global_budget(filings_env, monkeypatch)
        _cached_only(filings_env, {"risk_10k", "mda_10k"})

        events = _stream_events(
            client, "/api/company/AAPL/filings/stream", {"X-User-Id": "user_globalstream"}
        )
        refused = [e for e in events if e.get("status") == "budget_exceeded"]
        assert {e["step"] for e in refused} == _UNCACHED_STEPS
        assert {e["message"] for e in refused} == {llm_concurrency.GLOBAL_BUDGET_REACHED}
        assert {e["key"] for e in events if e.get("type") == "section"} == {"risk_10k", "mda_10k"}
        assert events[-1]["type"] == "complete"
        assert filings_env.llm.calls == 0
        assert llm_usage("user_globalstream") == 0


# ── Process-wide LLM dispatch concurrency cap ────────────────────────────


class TestFilingsConcurrencyCap:
    async def test_filings_llm_concurrency_capped(self, filings_env, monkeypatch):
        """Concurrent /filings requests must never exceed LLM_DISPATCH_CONCURRENCY
        in-flight LLM dispatches process-wide.

        Drives the app via httpx.AsyncClient (TestClient is sync) so we can
        actually fire requests in parallel. The fake chat model answers after
        a delay and records the most calls ever in flight at once.
        """
        import asyncio as _asyncio

        import httpx
        from api import llm_concurrency

        monkeypatch.setattr(llm_concurrency, "LLM_DISPATCH_CONCURRENCY", 3)
        llm_concurrency._rebuild_semaphore()
        llm = filings_env.llm
        llm.delay = 0.05

        headers = {"X-Google-Api-Key": "test-key", "X-User-Id": "user_conccap"}

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            # Fire 5 concurrent requests against distinct tickers (each
            # request also dispatches multiple sections internally; with
            # cap=3 the peak must never exceed 3 anywhere).
            responses = await _asyncio.gather(*[
                ac.get(f"/api/company/T{i}/filings", headers=headers)
                for i in range(5)
            ])

        assert [r.status_code for r in responses] == [200] * 5
        # Close on this loop: the DB work still queued when the requests
        # returned lands before the loop does.
        await db_module.close_db()

        peak = llm.peak_in_flight
        assert peak <= 3, f"observed peak {peak} > cap 3"
        assert peak >= 2, f"test setup didn't actually exercise concurrency (peak={peak})"

        # Restore the default semaphore size for the rest of the suite.
        monkeypatch.undo()
        llm_concurrency._rebuild_semaphore()


# ── Streaming endpoint (SSE) ───────────────────────────────────────────────


from contextlib import contextmanager


@contextmanager
def _no_keys():
    """Force a truly keyless request: the project .env may set GOOGLE_API_KEY,
    and with Clerk disabled the env key would otherwise resolve for an anon
    caller. Mirror the existing keyless tests' env-clearing pattern."""
    with patch.dict("os.environ", {}, clear=True):
        with patch("api.dependencies.os.getenv", return_value=None):
            yield


def _stream_events(client, path, headers=None):
    """Open the SSE filings stream and collect parsed `data:` events."""
    events = []
    with client.stream("GET", path, headers=headers or {}) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def _core_only(env):
    """Restrict the filer to core sections so the stream's conditional
    (Item 1/1C/3/7A) and XBRL sections produce no tasks — keeps the event set
    predictable."""
    env.replace(_tenk_filing())


_KEYED = {"X-Google-Api-Key": "test-key", "X-User-Id": "user_streamtest"}


class TestFilingsStream:
    """Characterization of GET /{ticker}/filings/stream (previously untested)."""

    def test_stream_generates_and_completes(self, client, filings_env):
        _core_only(filings_env)
        events = _stream_events(client, "/api/company/AAPL/filings/stream", _KEYED)
        types = [e.get("type") for e in events]
        assert "metadata" in types
        assert types[-1] == "complete"
        # Cache miss + key → core sections generate and stream a section payload.
        section_keys = {e["key"] for e in events if e.get("type") == "section"}
        assert {"risk_10k", "mda_10k", "balance"} <= section_keys
        statuses = {e["status"] for e in events if e.get("type") == "progress"}
        assert "done" in statuses
        risk = next(e for e in events if e.get("type") == "section" and e["key"] == "risk_10k")
        assert risk["data"]["filing_reference"]["accession"] == _MOCK_TENK_METADATA["accession"]

    def test_stream_serves_cached_without_llm(self, client, filings_env):
        _core_only(filings_env)
        filings_env.cache(_EVERYTHING)
        events = _stream_events(client, "/api/company/AAPL/filings/stream", _KEYED)
        statuses = {e["status"] for e in events if e.get("type") == "progress"}
        assert "cached" in statuses
        assert "done" not in statuses  # nothing generated
        assert filings_env.llm.calls == 0

    def test_stream_keyless_emits_needs_key(self, client, filings_env):
        _core_only(filings_env)
        with _no_keys():
            events = _stream_events(client, "/api/company/AAPL/filings/stream")
        statuses = {e["status"] for e in events if e.get("type") == "progress"}
        assert "needs_key" in statuses
        assert not any(e.get("type") == "section" for e in events)
        assert filings_env.llm.calls == 0


# ── failed extraction must never reach the LLM or the cache ────────────────


def _fail_extraction(env, *keys):
    """Every read of these sections raises, as a transient edgartools error does."""
    for form in ("10-K", "10-Q"):
        env.report(form).failures.update({key: 10**6 for key in keys})


class TestFailedExtractionNotAnalyzed:
    def test_stream_skips_section_whose_extraction_failed(self, client, filings_env):
        _core_only(filings_env)
        _fail_extraction(filings_env, "Item 1A")
        events = _stream_events(client, "/api/company/AAPL/filings/stream", _KEYED)

        assert events[-1]["type"] == "complete"
        section_keys = {e["key"] for e in events if e.get("type") == "section"}
        assert "risk_10k" not in section_keys and "risk_10q" not in section_keys
        assert "mda_10k" in section_keys
        assert "key_risks" not in filings_env.llm.analyses
        assert not filings_env.cached() & {"risk_10k", "risk_10q"}


    def test_stream_serves_cached_section_whose_extraction_failed(self, client, filings_env):
        """Keyed caller + transient extraction failure still gets the cached analysis,
        exactly as a keyless caller would."""
        _core_only(filings_env)
        _fail_extraction(filings_env, "Item 1A")
        filings_env.cache(_EVERYTHING)
        events = _stream_events(client, "/api/company/AAPL/filings/stream", _KEYED)

        section_keys = {e["key"] for e in events if e.get("type") == "section"}
        assert {"risk_10k", "risk_10q"} <= section_keys
        assert "key_risks" not in filings_env.llm.analyses


# ── unusable 8-K: both endpoints must report the same kind ─────────────────


def _unusable_event_8k(deps):
    """Event 8-K whose item text failed to extract (kept as kind 'event', empty
    raw text, so _plan_sections marks it cache_only)."""
    _core_only(deps)
    deps.replace(_event_8k(item_text=""))


def _cached_event_only(deps):
    """Cache holds an analysis for the 8-K event only; all other sections miss."""
    deps.cache({"event"}, {"event_type": "Leadership Change"})


class TestUnusableEightKKindParity:
    def _both(self, client):
        json_kind = client.get("/api/company/AAPL/filings", headers=_KEYED).json()["eightk"]["kind"]
        events = _stream_events(client, "/api/company/AAPL/filings/stream", _KEYED)
        metadata = next(e for e in events if e.get("type") == "metadata")
        return json_kind, metadata, events

    def test_stream_reports_none_when_unusable_and_uncached(self, client, filings_env):
        _unusable_event_8k(filings_env)
        json_kind, metadata, events = self._both(client)
        assert metadata["eightk_kind"] == "none"
        assert metadata["eightk_metadata"] is None
        assert not any(e.get("type") == "section" and e["form"] == "8-K" for e in events)
        assert json_kind == metadata["eightk_kind"]

    def test_stream_reports_event_and_emits_cached_section(self, client, filings_env):
        _unusable_event_8k(filings_env)
        _cached_event_only(filings_env)
        json_kind, metadata, events = self._both(client)
        assert metadata["eightk_kind"] == "event"
        assert metadata["eightk_metadata"] is not None
        sections = [e for e in events if e.get("type") == "section" and e["form"] == "8-K"]
        assert len(sections) == 1
        assert sections[0]["data"]["event_type"] == "Leadership Change"
        assert json_kind == metadata["eightk_kind"]
        assert "impact_assessment" not in filings_env.llm.analyses


# ── #5: keyless callers must not pay for raw section extraction ────────────


def _assert_no_raw_reads(env, *forms):
    """No section of the latest filing of these forms was read."""
    for form in forms:
        assert not env.report(form).reads, form


class TestKeylessSkipsRawExtraction:
    def test_stream_keyless_skips_raw_extraction(self, client, filings_env):
        _core_only(filings_env)
        with _no_keys():
            _stream_events(client, "/api/company/AAPL/filings/stream")
        _assert_no_raw_reads(filings_env, "10-K", "10-Q", "8-K")

    def test_get_keyless_skips_raw_extraction(self, client, filings_env):
        with _no_keys():
            client.get("/api/company/AAPL/filings")
        _assert_no_raw_reads(filings_env, "10-K", "10-Q")


# ── #6: budget charged per LLM analysis actually run ───────────────────────

_ENV_USER = "user_perSection"


def _cached_only(deps, cached_types):
    """Cache holds analyses for `cached_types` only; every other section misses."""
    deps.cache(cached_types)


def _generated(events):
    return [e["step"] for e in events if e.get("type") == "progress" and e.get("status") == "done"]


class TestBudgetChargedPerSection:
    def test_n_uncached_sections_charge_n(self, client, filings_env, temp_db, monkeypatch):
        _core_only(filings_env)  # risk/mda/balance 10-K, risk/mda 10-Q, 8-K earnings
        _cached_only(filings_env, {"risk_10k", "mda_10k"})
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")

        resp = client.get("/api/company/AAPL/filings", headers={"X-User-Id": _ENV_USER})
        assert resp.status_code == 200
        assert llm_usage(_ENV_USER) == 4

    def test_stream_n_uncached_sections_charge_n(self, client, filings_env, temp_db, monkeypatch):
        _core_only(filings_env)
        _cached_only(filings_env, {"balance"})
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")

        events = _stream_events(client, "/api/company/AAPL/filings/stream", {"X-User-Id": _ENV_USER})
        assert events[-1]["type"] == "complete"
        assert len(_generated(events)) == 5
        assert llm_usage(_ENV_USER) == 5

    def test_section_refused_a_dispatch_slot_charges_nothing(
        self, client, filings_env, temp_db, monkeypatch
    ):
        from api import llm_concurrency
        _core_only(filings_env)
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        monkeypatch.setattr(llm_concurrency, "LLM_DISPATCH_CONCURRENCY", 0)
        monkeypatch.setattr(llm_concurrency, "LLM_DISPATCH_WAIT_SECONDS", 0.01)
        llm_concurrency._rebuild_semaphore()

        resp = client.get("/api/company/AAPL/filings", headers={"X-User-Id": _ENV_USER})
        assert resp.status_code == 200
        assert filings_env.llm.calls == 0
        assert llm_usage(_ENV_USER) == 0

    def test_fully_cached_charges_nothing(self, client, filings_env, temp_db, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        filings_env.cache(_EVERYTHING)
        resp = client.get("/api/company/AAPL/filings", headers={"X-User-Id": _ENV_USER})
        assert resp.status_code == 200
        assert llm_usage(_ENV_USER) == 0

    def test_fully_cached_served_even_when_over_budget(self, client, filings_env, temp_db, monkeypatch):
        from api import llm_concurrency
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 1)
        asyncio.run(db_module.increment_llm_usage(_ENV_USER))
        filings_env.cache(_EVERYTHING)
        resp = client.get("/api/company/AAPL/filings", headers={"X-User-Id": _ENV_USER})
        assert resp.status_code == 200
        assert llm_usage(_ENV_USER) == 1

    def test_stream_fully_cached_charges_nothing(self, client, filings_env, temp_db, monkeypatch):
        _core_only(filings_env)
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        filings_env.cache(_EVERYTHING)
        events = _stream_events(client, "/api/company/AAPL/filings/stream", {"X-User-Id": _ENV_USER})
        assert events[-1]["type"] == "complete"
        assert llm_usage(_ENV_USER) == 0

    def test_stream_cache_only_miss_charges_nothing(self, client, filings_env, temp_db, monkeypatch):
        """Failed-extraction sections never generate, so their cache misses cost nothing."""
        _core_only(filings_env)
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        filings_env.replace(_tenk_filing(balance_sheet=False))  # no XBRL balance sheet
        filings_env.replace(tenq(
            _ACCESSION["10-Q"], _MOCK_TENQ_METADATA["filing_date"], "10-Q risk", balance_sheet=False,
        ))
        _fail_extraction(filings_env, "Item 1A", "Item 7", "Item 2")
        del filings_env.edgar.filings["8-K"]

        events = _stream_events(client, "/api/company/AAPL/filings/stream", {"X-User-Id": _ENV_USER})
        assert events[-1]["type"] == "complete"
        assert not any(e.get("type") == "section" for e in events)
        assert llm_usage(_ENV_USER) == 0


# ── Operator key only pays for operator_lendable models ─────────────────────


class _NamedCountingChatModel(CountingChatModel):
    """Reports `model` as its model name, as real provider chat models do."""

    model: str


def _google_model(*, lendable: bool):
    # Google, to match the GOOGLE_API_KEY the `signed_in` fixture sets.
    return model_where(provider="google_genai", operator_lendable=lendable)


class TestFilingsOperatorKeyAllowlist:
    """With Clerk enabled, a signed-in user without their own key gets the
    operator's key only for operator_lendable models; an explicitly requested
    model the operator won't lend is `needs_key`, exactly like a keyless caller.
    (Without an explicit request the endpoint falls back to a lendable model
    instead — see tests/test_filings_model_fallback.py.)"""

    @pytest.fixture
    def signed_in(self, clerk_env, rsa_keypair, monkeypatch):
        for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEFAULT_MODEL_ID"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
        priv, _ = rsa_keypair
        return {"X-Clerk-Session-Token": _make_token(priv)}

    def test_non_lendable_model_needs_own_key(self, client, filings_env, temp_db, signed_in):
        _core_only(filings_env)
        headers = {**signed_in, "X-Model-Id": _google_model(lendable=False).id}

        resp = client.get("/api/company/AAPL/filings", headers=headers)
        assert resp.status_code == 200
        assert set(resp.json()["tenk"]) == {"metadata"}  # no analyses generated
        events = _stream_events(client, "/api/company/AAPL/filings/stream", headers)
        statuses = {e["status"] for e in events if e.get("type") == "progress" and e["step"] != "edgar_fetch"}
        assert statuses == {"needs_key"}

        _assert_no_raw_reads(filings_env, "10-K", "10-Q")  # treated as keyless
        assert filings_env.llm.calls == 0
        assert llm_usage(TEST_SUB) == 0

    def test_lendable_model_runs_on_operator_key(self, client, filings_env, temp_db, signed_in):
        _core_only(filings_env)
        headers = {**signed_in, "X-Model-Id": _google_model(lendable=True).id}

        events = _stream_events(client, "/api/company/AAPL/filings/stream", headers)
        assert len(_generated(events)) == 6
        assert llm_usage(TEST_SUB) == 6

    def test_sections_are_charged_by_the_models_price(self, client, filings_env, temp_db, signed_in):
        """One budget unit is one default-model call: a pricier lendable
        model's section costs its price ratio in units."""
        from tests.test_llm_budget import budget_units
        _core_only(filings_env)
        pricier = [m for m in models_where(provider="google_genai", operator_lendable=True) if budget_units(m) > 1]
        if not pricier:
            pytest.skip("no lendable Google model priced above the default model")
        model = pricier[0]
        llm = _NamedCountingChatModel(model=model.id)

        with patch("agents.llm_factory.create_llm", return_value=llm):
            events = _stream_events(
                client, "/api/company/AAPL/filings/stream", {**signed_in, "X-Model-Id": model.id},
            )
        assert len(_generated(events)) == 6
        assert llm_usage(TEST_SUB) == 6 * budget_units(model)

    def test_own_key_runs_non_lendable_model(self, client, filings_env, temp_db, signed_in):
        _core_only(filings_env)

        events = _stream_events(
            client, "/api/company/AAPL/filings/stream",
            {**signed_in, "X-Model-Id": _google_model(lendable=False).id, "X-Google-Api-Key": "their-key"},
        )
        assert len(_generated(events)) == 6
        assert llm_usage(TEST_SUB) == 0  # BYOK: operator not charged
