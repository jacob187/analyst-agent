"""The ``analyst-mcp`` server, driven through the MCP SDK's in-memory client.

EDGAR is the in-memory fake from tests/sec_fakes.py, yfinance a fixture
``Ticker``, the analysis cache a real temp SQLite file. No provider key is set
and no network is used.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path

import edgar as edgartools
import pandas as pd
import pytest
from edgar import CompanyNotFoundError
from mcp import Client, StdioServerParameters

from agents.mcp_server import server as mcp_server
from agents.mcp_server.paging import PAGE_CHARS
from agents.mcp_server.server import build_server
from agents.sec_workflow.section_changes import filing_changes, format_changes
from agents.technical_workflow import indicator_window
from api import db
from tests.sec_fakes import CIK, FakeEdgar, FakeEightK, FakeFiling, eightk, tenk, tenq, twentyf

REPO = Path(__file__).resolve().parent.parent
TICKER = "TSTC"
K0, K1 = "0000320193-24-000100", "0000320193-25-000101"
Q2, Q3 = "0000320193-26-000110", "0000320193-26-000111"
E1 = "0000320193-26-000120"
F1 = "0000320193-25-000300"
NO_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
SEC_HEADER = "MCP Test mcp-test@example.com"
PROVIDER_KEYS = ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
SEC_TOOLS = {
    "get_filing_section": {"ticker": TICKER, "form": "10-K", "item": "1A"},
    "get_financial_statement": {"ticker": TICKER, "statement": "income"},
    "verify_figures": {"ticker": TICKER, "text": "Net sales were $420.0 billion in fiscal 2025."},
    "get_section_changes": {"ticker": TICKER},
    "get_latest_8k": {"ticker": TICKER},
    "get_cached_analysis": {"ticker": TICKER, "analysis_type": "risk_10k"},
}
TICKER_TOOLS = [*SEC_TOOLS, "get_technical_analysis", "get_price_patterns", "get_multi_timeframe_analysis"]

# A 35,000-character risk-factors section: numbered lines, so any lost,
# repeated or reordered character shows.
LONG_RISK = "".join(f"Risk {i:05d}: supply, demand and currency exposure.\n" for i in range(700))[:35_000]
OLD_RISK = "Supply chain concentration.\n\nCurrency exposure."
NEW_RISK = "Supply chain concentration.\n\nAI regulation could restrict our products."


@pytest.fixture(autouse=True)
def _environment(monkeypatch, temp_db_path):
    """No provider key, a test SEC identity, and ``DB_PATH`` at a temp file
    (absent unless a test asks for ``temp_db``), never the dev DB."""
    for key in PROVIDER_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SEC_HEADER", SEC_HEADER)
    indicator_window._retriever_cache.clear()
    yield
    indicator_window._retriever_cache.clear()


@pytest.fixture
def fake_edgar(monkeypatch) -> FakeEdgar:
    fake = FakeEdgar()
    fake.publish(tenk(K0, "2024-11-01", OLD_RISK, conditional=True))
    fake.publish(tenk(K1, "2025-11-01", LONG_RISK, conditional=True))
    fake.publish(tenq(Q3, "2026-08-01", "10-Q risk", statements=True))
    fake.publish(eightk(E1, "2026-10-30", item_text="Results of operations for the fourth quarter."))
    return fake.install(monkeypatch)


async def _call(name: str, args: dict | None = None):
    async with Client(build_server()) as client:
        return await client.call_tool(name, args or {})


def _text(result) -> str:
    return "".join(block.text for block in result.content)


async def _ok(name: str, args: dict | None = None):
    result = await _call(name, args)
    assert not result.is_error, _text(result)
    return result


async def _data(name: str, args: dict | None = None) -> dict:
    return json.loads(_text(await _ok(name, args)))


async def _error(name: str, args: dict | None = None) -> str:
    result = await _call(name, args)
    assert result.is_error, _text(result)
    message = _text(result)
    assert "\n" not in message and "Traceback" not in message
    return message


# ── AC1: the tool list ──────────────────────────────────────────────────────

EXPECTED_TOOLS = {
    "get_filing_section": ({"ticker", "form", "item"}, {"offset"}),
    "get_financial_statement": ({"ticker", "statement"}, set()),
    "verify_figures": ({"ticker", "text"}, set()),
    "get_section_changes": ({"ticker"}, {"form", "item"}),
    "get_latest_8k": ({"ticker"}, {"item", "offset"}),
    "get_technical_analysis": ({"ticker"}, set()),
    "get_price_patterns": ({"ticker"}, set()),
    "get_multi_timeframe_analysis": ({"ticker"}, set()),
    "get_market_overview": (set(), set()),
    "get_cached_analysis": ({"ticker", "analysis_type"}, set()),
}


async def test_lists_the_pinned_tools_each_with_a_description_and_input_schema():
    async with Client(build_server()) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert set(tools) == set(EXPECTED_TOOLS)
    for name, (required, optional) in EXPECTED_TOOLS.items():
        schema = tools[name].input_schema
        assert len(tools[name].description) > 40, name
        assert schema["type"] == "object"
        assert set(schema.get("required", [])) == required, name
        assert set(schema["properties"]) == required | optional, name
        assert tools[name].annotations.read_only_hint is True
    assert tools["get_filing_section"].input_schema["properties"]["form"]["enum"] == ["10-K", "10-Q", "20-F"]
    assert tools["get_financial_statement"].input_schema["properties"]["statement"]["enum"] == [
        "income", "balance", "cashflow",
    ]
    assert set(tools["get_cached_analysis"].input_schema["properties"]["analysis_type"]["enum"]) == {
        "risk_10k", "risk_10q", "mda_10k", "mda_10q", "balance", "balance_10q", "earnings", "event",
        "business", "cybersecurity", "legal", "market_risk", "income_stmt", "cashflow",
    }


def test_analyst_mcp_script_entry_runs_main():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert project["project"]["scripts"]["analyst-mcp"] == "agents.mcp_server.server:main"


def _subprocess_env(tmp_path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in PROVIDER_KEYS and k != "SEC_HEADER"}
    env["DB_PATH"] = str(tmp_path / "absent.db")
    return env


async def test_the_installed_script_serves_on_stdio_without_sec_header_or_provider_keys(tmp_path):
    script = Path(sys.executable).parent / "analyst-mcp"
    params = StdioServerParameters(command=str(script), env=_subprocess_env(tmp_path), cwd=str(tmp_path))
    async with Client(params) as client:
        server_name = client.server_info.name
        names = {tool.name for tool in (await client.list_tools()).tools}
        refused = await client.call_tool("get_filing_section", {"ticker": "AAPL", "form": "10-K", "item": "1A"})

    assert server_name == "analyst-agent"
    assert names == set(EXPECTED_TOOLS)
    assert refused.is_error and "SEC_HEADER" in _text(refused)
    assert not (tmp_path / "absent.db").exists()


# ── AC2: no LLM ─────────────────────────────────────────────────────────────


def test_starting_the_server_imports_no_llm_provider_or_langgraph(tmp_path):
    code = (
        "import asyncio, json, sys\n"
        "from mcp import Client\n"
        "from agents.mcp_server.server import build_server\n"
        "async def run():\n"
        "    async with Client(build_server()) as client:\n"
        "        await client.list_tools()\n"
        "asyncio.run(run())\n"
        "banned = ('langgraph', 'langchain_google_genai', 'langchain_openai', 'langchain_anthropic')\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in banned)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=_subprocess_env(tmp_path),
        capture_output=True, text=True, timeout=120, check=True,
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []


# ── AC3: SEC_HEADER ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", list(SEC_TOOLS))
async def test_sec_tools_without_sec_header_ask_for_it_and_never_reach_edgar(name, fake_edgar, monkeypatch, temp_db_path):
    monkeypatch.delenv("SEC_HEADER")
    temp_db_path.touch()  # get_cached_analysis answers "not cached" without a cache file

    message = await _error(name, SEC_TOOLS[name])

    assert "SEC_HEADER" in message and "Name email@example.com" in message
    assert fake_edgar.companies == 0


async def test_stock_and_market_tools_work_without_sec_header(fake_yfinance, monkeypatch):
    monkeypatch.delenv("SEC_HEADER")

    assert "Technical Analysis for TSTC" in _text(await _ok("get_technical_analysis", {"ticker": TICKER}))
    assert "S&P 500" in _text(await _ok("get_market_overview"))


def test_startup_sets_the_edgar_identity_from_sec_header_once():
    previous = edgartools.get_identity()
    try:
        assert mcp_server.set_sec_identity() == SEC_HEADER
        assert edgartools.get_identity() == SEC_HEADER
    finally:
        edgartools.set_identity(previous)


def test_startup_without_sec_header_leaves_the_identity_alone(monkeypatch):
    monkeypatch.delenv("SEC_HEADER")
    previous = edgartools.get_identity()

    assert mcp_server.set_sec_identity() is None
    assert edgartools.get_identity() == previous


async def test_tool_calls_never_set_the_edgar_identity(fake_edgar, monkeypatch):
    def refuse(_header):
        raise AssertionError("set_identity called during a tool call")

    monkeypatch.setattr(edgartools, "set_identity", refuse)

    await _ok("get_filing_section", SEC_TOOLS["get_filing_section"])
    await _ok("verify_figures", SEC_TOOLS["verify_figures"])


# ── AC4: validation at the boundary ─────────────────────────────────────────


@pytest.mark.parametrize("name", TICKER_TOOLS)
@pytest.mark.parametrize("ticker", ["AAPL; rm -rf /", "../../etc", "TOOLONGTICKER", ""])
async def test_an_invalid_ticker_is_a_one_line_tool_error_before_any_lookup(name, ticker, fake_edgar, fake_yfinance):
    args = {**SEC_TOOLS.get(name, {}), "ticker": ticker}

    assert "Invalid ticker" in await _error(name, args)
    assert fake_edgar.companies == 0 and fake_yfinance.created == []


@pytest.mark.parametrize(("name", "args", "expected"), [
    ("get_filing_section", {"form": "10-Q", "item": "7"}, "valid items: 1A, 2, 3, 4, 5"),
    ("get_filing_section", {"form": "20-F", "item": "1C"}, "valid items: 1, 1A, 7"),
    ("get_filing_section", {"form": "8-K", "item": "1A"}, "valid: 10-K, 10-Q, 20-F"),
    ("get_section_changes", {"form": "10-K", "item": "2"}, "valid items: 1A, 7"),
    ("get_section_changes", {"form": "20-F", "item": "1A"}, "valid: 10-K, 10-Q"),
    ("get_financial_statement", {"statement": "equity"}, "valid: income, balance, cashflow"),
    ("get_cached_analysis", {"analysis_type": "summary"}, "valid: risk_10k"),
    ("get_latest_8k", {"item": "two"}, "e.g. '2.02'"),
])
async def test_an_unsupported_choice_is_a_one_line_tool_error(name, args, expected, fake_edgar):
    message = await _error(name, {**SEC_TOOLS[name], **args})

    assert expected in message
    assert fake_edgar.companies == 0


@pytest.mark.parametrize("offset", [-1, 35_000, 1_000_000])
async def test_an_out_of_range_offset_is_a_one_line_tool_error(offset, fake_edgar):
    message = await _error("get_filing_section", {**SEC_TOOLS["get_filing_section"], "offset": offset})

    assert f"offset {offset} is outside the section" in message and "35000 characters" in message


@pytest.mark.parametrize("name", list(SEC_TOOLS))
async def test_an_unknown_company_is_company_not_found_with_suggestions(name, monkeypatch, temp_db_path):
    temp_db_path.touch()  # get_cached_analysis answers "not cached" without a cache file
    fake = FakeEdgar()
    fake.outage = CompanyNotFoundError("NOPE", suggestions=[{"ticker": "NOPX", "company": "NOPX CORP"}])
    fake.install(monkeypatch)

    message = await _error(name, {**SEC_TOOLS[name], "ticker": "NOPE"})

    assert "Company not found: 'NOPE'" in message and "Did you mean: NOPX" in message


async def test_an_edgar_outage_is_a_one_line_tool_error(monkeypatch):
    fake = FakeEdgar()
    fake.outage = ConnectionError("EDGAR returned 503\nService Unavailable")
    fake.install(monkeypatch)

    message = await _error("get_filing_section", SEC_TOOLS["get_filing_section"])

    assert "SEC EDGAR lookup for TSTC failed" in message and "503" in message


# ── AC5: filing sections, paged ─────────────────────────────────────────────


async def test_a_long_section_reads_back_exactly_page_by_page(fake_edgar):
    pages, offset = [], 0
    while offset is not None:
        page = await _data("get_filing_section", {"ticker": "tstc", "form": "10-k", "item": "Item 1a", "offset": offset})
        pages.append(page)
        offset = page["next_offset"]

    assert "".join(p["text"] for p in pages) == LONG_RISK
    assert [p["offset"] for p in pages] == [0, 10_000, 20_000, 30_000]
    assert [p["next_offset"] for p in pages] == [10_000, 20_000, 30_000, None]
    assert all(p["total_chars"] == 35_000 and len(p["text"]) <= PAGE_CHARS for p in pages)
    first = pages[0]
    assert (first["ticker"], first["form"], first["item"]) == (TICKER, "10-K", "1A")
    assert (first["filing_date"], first["accession"]) == ("2025-11-01", K1)
    assert first["url"] == f"https://www.sec.gov/Archives/edgar/data/{CIK}/{K1.replace('-', '')}/"


async def test_a_short_section_is_one_page(fake_edgar):
    page = await _data("get_filing_section", {"ticker": TICKER, "form": "10-K", "item": "7A"})

    assert page["text"] == "Item 7A market risk text"
    assert (page["total_chars"], page["next_offset"]) == (len(page["text"]), None)


async def test_a_20f_section_is_read_through_its_named_accessor(monkeypatch):
    fake = FakeEdgar()
    fake.publish(twentyf("0000320193-25-000300", "2025-04-01", "20-F risk text", mda="20-F MD&A text"))
    fake.install(monkeypatch)

    page = await _data("get_filing_section", {"ticker": TICKER, "form": "20-F", "item": "7"})

    assert (page["form"], page["accession"], page["text"]) == ("20-F", "0000320193-25-000300", "20-F MD&A text")


async def test_a_section_the_filing_lacks_is_a_tool_error(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", "risk", conditional=True, omit=("Item 1C",)))
    fake.install(monkeypatch)

    message = await _error("get_filing_section", {"ticker": TICKER, "form": "10-K", "item": "1C"})

    assert "TSTC 10-K Item 1C not available" in message


# ── AC6: verify_figures ─────────────────────────────────────────────────────


async def test_verify_figures_checks_each_figure_with_the_chats_figure_checker(fake_edgar):
    text = (
        "In fiscal 2025, TESTCO's net sales were $420.0 billion and net income was $110.0 billion. "
        "Microsoft's net income was $88.1 billion in FY2025."
    )

    data = await _data("verify_figures", {"ticker": TICKER, "text": text})

    checks = data["checks"]
    assert [(c["text"], c["status"]) for c in checks] == [("$420.0 billion", "verified"), ("$110.0 billion", "mismatch")]
    verified, mismatch = checks
    assert (verified["concept"], verified["fiscal_period"], verified["accession"]) == (
        "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax", "FY2025", K1,
    )
    assert math.isclose(verified["filing_value"], 420e9)
    assert (mismatch["concept"], mismatch["fiscal_period"]) == ("us-gaap_NetIncomeLoss", "FY2025")
    assert math.isclose(mismatch["filing_value"], 102e9)
    assert text[mismatch["start"]:mismatch["end"]] == "$110.0 billion"
    assert {"form": "10-K", "filing_date": "2025-11-01", "accession": K1} in data["checked_against"]


async def test_verify_figures_without_figures_returns_no_checks(fake_edgar):
    data = await _data("verify_figures", {"ticker": TICKER, "text": "TESTCO had a strong year."})

    assert data["checks"] == [] and "no statement figures" in data["note"]


async def test_verify_figures_without_xbrl_facts_says_nothing_was_checked(monkeypatch):
    fake = FakeEdgar()  # a 20-F filer: no 10-K or 10-Q statements
    fake.publish(twentyf(F1, "2025-04-01", "20-F risk text"))
    fake.install(monkeypatch)

    data = await _data("verify_figures", {"ticker": TICKER, "text": "Net sales were $420.0 billion in fiscal 2025."})

    assert data["checks"] == [] and data["checked_against"] == []
    assert data["note"] == "No XBRL statement facts in TSTC's latest 10-K or 10-Q; nothing was checked."


@pytest.mark.parametrize(("text", "expected"), [
    ("   ", "text is empty"),
    ("$1 " * 7_000, "the limit is 20,000: verify the text in parts"),
], ids=["empty", "over-limit"])
async def test_verify_figures_rejects_empty_or_oversized_text(text, expected, fake_edgar):
    assert expected in await _error("verify_figures", {"ticker": TICKER, "text": text})
    assert fake_edgar.companies == 0


# Just under the limit, with no figure to look up, yet the figure scan (which
# grows with the square of a line's length) takes over a second on it.
SLOW_TEXT = "revenue " * 2_370 + "$1 million"


async def test_a_slow_figure_check_does_not_stall_other_tool_calls(fake_edgar, fake_yfinance):
    finished: list[str] = []
    async with Client(build_server()) as client:
        # Look the filings up first, so the slow call goes straight to the scan.
        await client.call_tool("verify_figures", SEC_TOOLS["verify_figures"])

        async def call(name: str, args: dict) -> None:
            result = await client.call_tool(name, args)
            assert not result.is_error, _text(result)
            finished.append(name)

        slow = asyncio.create_task(call("verify_figures", {"ticker": TICKER, "text": SLOW_TEXT}))
        await asyncio.sleep(0.1)
        await call("get_market_overview", {})
        await slow

    assert finished == ["get_market_overview", "verify_figures"]


# ── AC7: get_cached_analysis ────────────────────────────────────────────────


async def _store(form: str, accession: str, analysis_type: str, analysis: dict) -> None:
    await db.save_filing_analysis(TICKER, form, accession, analysis_type, json.dumps(analysis))


async def test_a_cached_analysis_of_the_latest_filing_is_served_with_its_filing(fake_edgar, temp_db):
    await _store("10-K", K1, "risk_10k", {"summary": "stored risk analysis"})

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})

    assert data["cached"] is True
    assert data["analysis"] == {"summary": "stored risk analysis"}
    assert (data["form"], data["filing_date"], data["accession"]) == ("10-K", "2025-11-01", K1)
    assert data["analyzed_at"].endswith("+00:00")


async def test_an_8k_analysis_is_looked_up_under_the_latest_8k(fake_edgar, temp_db):
    await _store("8-K", E1, "earnings", {"summary": "stored earnings analysis"})

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "earnings"})

    assert (data["cached"], data["form"], data["accession"]) == (True, "8-K", E1)


async def test_a_20f_filers_annual_analysis_is_found_under_the_10k_key(monkeypatch, temp_db):
    fake = FakeEdgar()
    fake.publish(twentyf("0000320193-25-000300", "2025-04-01", "20-F risk text"))
    fake.install(monkeypatch)
    await _store("10-K", "0000320193-25-000300", "mda_10k", {"summary": "20-F MD&A analysis"})

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "mda_10k"})

    assert (data["cached"], data["form"], data["accession"]) == (True, "20-F", "0000320193-25-000300")


async def test_a_miss_points_to_the_source_tool_and_generates_nothing(fake_edgar, temp_db):
    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "mda_10k"})

    assert data["cached"] is False
    assert K1 in data["reason"]
    assert "get_filing_section(ticker='TSTC', form='10-K', item='7')" in data["next_step"]
    assert await db.count_filing_analyses(["mda_10k"]) == {}


async def test_an_analysis_of_an_older_filing_is_not_cached(fake_edgar, temp_db):
    await _store("10-K", K0, "risk_10k", {"summary": "last year's analysis"})

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})

    assert data["cached"] is False and "get_filing_section" in data["next_step"]


async def test_a_statement_analysis_miss_points_to_get_financial_statement(fake_edgar, temp_db):
    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "cashflow"})

    assert data["cached"] is False
    assert "get_financial_statement(ticker='TSTC', statement='cashflow')" in data["next_step"]


def _twentyf_filer(monkeypatch) -> FakeEdgar:
    fake = FakeEdgar()
    fake.publish(twentyf(F1, "2025-04-01", "20-F risk text"))
    return fake.install(monkeypatch)


@pytest.mark.parametrize(("analysis_type", "source"), [
    ("risk_10k", "get_filing_section(ticker='TSTC', form='20-F', item='1A')"),
    ("mda_10k", "get_filing_section(ticker='TSTC', form='20-F', item='7')"),
    ("business", "get_filing_section(ticker='TSTC', form='20-F', item='1')"),
])
async def test_a_20f_filers_miss_points_to_its_20f_item(analysis_type, source, monkeypatch, temp_db):
    _twentyf_filer(monkeypatch)

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": analysis_type})

    assert data["cached"] is False and F1 in data["reason"]
    assert source in data["next_step"] and "10-K" not in data["next_step"]


@pytest.mark.parametrize("analysis_type", ["balance", "income_stmt", "cashflow", "cybersecurity", "legal", "market_risk"])
async def test_a_20f_filers_miss_with_no_20f_source_says_it_is_unavailable(analysis_type, monkeypatch, temp_db):
    _twentyf_filer(monkeypatch)

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": analysis_type})

    assert data["cached"] is False
    assert "not available for 20-F filers" in data["next_step"]
    assert "get_financial_statement" not in data["next_step"] and "10-K" not in data["next_step"]


async def test_a_company_with_no_filing_of_the_form_is_not_cached(monkeypatch, temp_db):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", "risk"))
    fake.install(monkeypatch)

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10q"})

    assert (data["cached"], data["reason"]) == (False, "TSTC has no 10-Q filing.")


async def test_without_a_db_file_it_is_not_cached_and_no_file_is_created(fake_edgar, temp_db_path):
    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})

    assert data["cached"] is False and "No local analysis cache" in data["reason"]
    # The filer's form isn't looked up, so the miss names both annual sources.
    assert "get_filing_section(ticker='TSTC', form='10-K', item='1A')" in data["next_step"]
    assert "get_filing_section(ticker='TSTC', form='20-F', item='1A')" in data["next_step"]
    assert not temp_db_path.exists()


async def test_without_a_db_file_or_sec_header_it_is_not_cached_and_never_reaches_edgar(
    fake_edgar, monkeypatch, temp_db_path
):
    monkeypatch.delenv("SEC_HEADER")

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})

    assert data["cached"] is False and "No local analysis cache" in data["reason"]
    assert fake_edgar.companies == 0


@NO_ROOT
async def test_an_untraversable_cache_directory_is_cache_unreadable(fake_edgar, monkeypatch, tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    monkeypatch.setattr(db, "DB_PATH", locked / "chats.db")
    locked.chmod(0)
    try:
        data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})
    finally:
        locked.chmod(0o755)

    assert data["cached"] is False
    assert data["reason"].startswith("cache unreadable: ") and "Permission denied" in data["reason"]
    assert fake_edgar.companies == 0


def _files(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


async def test_reading_the_cache_writes_nothing_and_opens_no_app_connection(fake_edgar, temp_db):
    await _store("10-K", K1, "risk_10k", {"summary": "stored risk analysis"})
    await db.close_db()
    # A rollback-journal file: a read-only open of it creates no -wal/-shm.
    with sqlite3.connect(temp_db) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    conn.close()
    before = _files(temp_db.parent)

    async with Client(build_server()) as client:
        result = await client.call_tool("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})
        assert db._db is None

    assert json.loads(_text(result))["cached"] is True
    assert _files(temp_db.parent) == before


def _app_closed(temp_db: Path) -> bytes:
    """The app's WAL database as the app leaves it closed: no -wal/-shm."""
    assert not temp_db.with_name(temp_db.name + "-wal").exists()
    return temp_db.read_bytes()


async def test_reading_the_apps_wal_cache_never_modifies_the_database(fake_edgar, temp_db):
    await _store("10-K", K1, "risk_10k", {"summary": "stored risk analysis"})
    await db.close_db()
    before = _app_closed(temp_db)

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})

    assert data["cached"] is True
    assert temp_db.read_bytes() == before
    # SQLite may leave its -wal/-shm files beside a WAL database; nothing else.
    assert set(_files(temp_db.parent)) <= {temp_db.name, f"{temp_db.name}-wal", f"{temp_db.name}-shm"}


@NO_ROOT
async def test_the_apps_wal_cache_in_a_read_only_directory_is_cache_unreadable(fake_edgar, temp_db):
    await _store("10-K", K1, "risk_10k", {"summary": "stored risk analysis"})
    await db.close_db()
    _app_closed(temp_db)
    temp_db.parent.chmod(0o555)  # SQLite can't create the -shm it needs
    try:
        data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})
    finally:
        temp_db.parent.chmod(0o755)

    assert data["cached"] is False
    assert data["reason"].startswith("cache unreadable: ") and "readonly" in data["reason"]


@pytest.mark.parametrize("content", [
    b"not a database " * 100,
    None,  # a valid SQLite file without the filing_analyses table
], ids=["not-sqlite", "no-table"])
async def test_an_unreadable_cache_is_reported_as_such_not_as_a_miss(content, fake_edgar, temp_db_path):
    if content is None:
        with sqlite3.connect(temp_db_path) as conn:
            conn.execute("CREATE TABLE other (x)")
        conn.close()
    else:
        temp_db_path.write_bytes(content)
    before = _files(temp_db_path.parent)

    data = await _data("get_cached_analysis", {"ticker": TICKER, "analysis_type": "risk_10k"})

    assert data["cached"] is False
    assert data["reason"].startswith("cache unreadable: ") and "\n" not in data["reason"]
    assert "get_filing_section" in data["next_step"]
    assert _files(temp_db_path.parent) == before


# ── AC8: section changes ────────────────────────────────────────────────────


async def test_section_changes_are_the_cores_bounded_text(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K0, "2024-11-01", OLD_RISK))
    fake.publish(tenk(K1, "2025-11-01", NEW_RISK))
    fake.install(monkeypatch)

    text = _text(await _ok("get_section_changes", {"ticker": TICKER}))

    assert text == format_changes(filing_changes(TICKER, "10-K", "1A"))
    assert f"Current: 10-K filed 2025-11-01 (accession {K1})" in text
    assert "[Added] AI regulation could restrict our products." in text


@pytest.mark.parametrize(("form", "item", "compared"), [
    ("10k", "Item1A", ("10-K", "1A")),
    ("", "", ("10-K", "1A")),
    (" 10 q ", "item 2", ("10-Q", "2")),
], ids=["loose", "blank", "spaced"])
async def test_section_changes_take_the_chat_tools_spellings_and_blank_defaults(form, item, compared, monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K0, "2024-11-01", OLD_RISK))
    fake.publish(tenk(K1, "2025-11-01", NEW_RISK))
    fake.publish(tenq(Q2, "2026-05-01", "10-Q risk", mda="Revenue grew."))
    fake.publish(tenq(Q3, "2026-08-01", "10-Q risk", mda="Revenue grew.\n\nMargins narrowed."))
    fake.install(monkeypatch)

    text = _text(await _ok("get_section_changes", {"ticker": TICKER, "form": form, "item": item}))

    assert text == format_changes(filing_changes(TICKER, *compared))


async def test_many_section_changes_stay_within_the_size_bound(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K0, "2024-11-01", "\n\n".join(f"Old risk number {i} " * 20 for i in range(300))))
    fake.publish(tenk(K1, "2025-11-01", "\n\n".join(f"New exposure {i} wording " * 20 for i in range(300))))
    fake.install(monkeypatch)

    text = _text(await _ok("get_section_changes", {"ticker": TICKER, "form": "10-K", "item": "1A"}))

    assert len(text) <= 12_000 and "more changes not shown" in text


async def test_section_changes_without_a_previous_filing_are_a_tool_error(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", NEW_RISK))
    fake.install(monkeypatch)

    message = await _error("get_section_changes", {"ticker": TICKER})

    assert "No changes to compare for TSTC 10-K Item 1A" in message and "filing before the latest" in message


# ── 8-K and statements ──────────────────────────────────────────────────────


async def test_latest_8k_overview_cites_the_filing(fake_edgar):
    data = await _data("get_latest_8k", {"ticker": TICKER})

    assert (data["form"], data["filing_date"], data["accession"]) == ("8-K", "2026-10-30", E1)
    assert data["items"] == ["2.02"] and data["has_earnings"] is True
    assert data["url"].endswith(f"/{E1.replace('-', '')}/")
    assert "Items: 2.02" in data["text"]


@pytest.mark.parametrize("item", ["", "   "], ids=["empty", "whitespace"])
async def test_a_blank_8k_item_returns_the_overview(item, fake_edgar):
    data = await _data("get_latest_8k", {"ticker": TICKER, "item": item})

    assert "item" not in data
    assert data["accession"] == E1 and "Items: 2.02" in data["text"]


async def test_latest_8k_item_returns_its_text(fake_edgar):
    data = await _data("get_latest_8k", {"ticker": TICKER, "item": "2.02"})

    assert (data["item"], data["accession"]) == ("2.02", E1)
    assert data["text"] == "Results of operations for the fourth quarter."


class _EdgarEightK(FakeEightK):
    """edgartools' ``EightK`` lists its items as 'Item 5.02' and looks one up
    as 'Item 5.02', '5.02' or 'item_502'."""

    def __getitem__(self, item: str) -> str | None:
        wanted = re.sub(r"^item[\s_]*", "", item.strip().lower()).replace(".", "")
        for name, text in self._items.items():
            if name.lower().removeprefix("item ").replace(".", "") == wanted:
                return text
        return None


def _edgar_8k(monkeypatch, officer_text: str = "A new chief financial officer was appointed.") -> FakeEdgar:
    items = {"Item 5.02": officer_text, "Item 9.01": "Financial statements and exhibits."}
    fake = FakeEdgar()
    fake.publish(FakeFiling("8-K", E1, date(2026, 10, 30), _EdgarEightK(items, False, "2026-10-30")))
    return fake.install(monkeypatch)


@pytest.mark.parametrize("item", ["Item 5.02", "5.02", "item 5.02", " ITEM 5.02 "])
async def test_an_8k_item_is_read_by_number_or_as_the_overview_lists_it(item, monkeypatch):
    _edgar_8k(monkeypatch)

    data = await _data("get_latest_8k", {"ticker": TICKER, "item": item})

    assert (data["item"], data["text"]) == ("5.02", "A new chief financial officer was appointed.")


async def test_every_8k_item_the_overview_lists_reads_back(monkeypatch):
    _edgar_8k(monkeypatch)
    overview = await _data("get_latest_8k", {"ticker": TICKER})

    texts = [(await _data("get_latest_8k", {"ticker": TICKER, "item": item}))["text"] for item in overview["items"]]

    assert overview["items"] == ["Item 5.02", "Item 9.01"]
    assert texts == ["A new chief financial officer was appointed.", "Financial statements and exhibits."]


async def test_a_long_8k_item_reads_back_exactly_page_by_page(monkeypatch):
    _edgar_8k(monkeypatch, officer_text=LONG_RISK)
    pages, offset = [], 0
    while offset is not None:
        page = await _data("get_latest_8k", {"ticker": TICKER, "item": "5.02", "offset": offset})
        pages.append(page)
        offset = page["next_offset"]

    assert "".join(p["text"] for p in pages) == LONG_RISK
    assert [p["offset"] for p in pages] == [0, 10_000, 20_000, 30_000]
    assert [p["next_offset"] for p in pages] == [10_000, 20_000, 30_000, None]
    assert all(p["total_chars"] == 35_000 and len(p["text"]) <= PAGE_CHARS for p in pages)
    assert all((p["item"], p["accession"]) == ("5.02", E1) for p in pages)


@pytest.mark.parametrize("offset", [-1, 35_000])
async def test_an_out_of_range_8k_item_offset_is_a_one_line_tool_error(offset, monkeypatch):
    _edgar_8k(monkeypatch, officer_text=LONG_RISK)

    message = await _error("get_latest_8k", {"ticker": TICKER, "item": "5.02", "offset": offset})

    assert f"offset {offset} is outside the section" in message and "35000 characters" in message


async def test_an_8k_offset_without_an_item_is_a_tool_error(fake_edgar):
    message = await _error("get_latest_8k", {"ticker": TICKER, "offset": 10_000})

    assert "offset pages an item's text" in message
    assert fake_edgar.companies == 0


async def test_an_8k_item_the_filing_lacks_is_a_tool_error(fake_edgar):
    assert "Item 5.02 is not in TSTC's latest 8-K (its items: 2.02)" in await _error(
        "get_latest_8k", {"ticker": TICKER, "item": "5.02"}
    )


async def test_no_8k_is_a_tool_error(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", "risk"))
    fake.install(monkeypatch)

    assert "No 8-K available for TSTC" in await _error("get_latest_8k", {"ticker": TICKER})


async def test_financial_statement_lists_the_xbrl_lines_with_their_filing(fake_edgar):
    text = _text(await _ok("get_financial_statement", {"ticker": TICKER, "statement": "Income"}))

    assert f"10-K {K1}" in text and f"10-Q {Q3}" in text
    assert "Net sales: FY2025 $420,000,000,000" in text


async def test_a_statement_the_filings_lack_is_a_tool_error(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", "risk"))  # balance sheet only
    fake.install(monkeypatch)

    assert "No cash flow statement data found" in await _error(
        "get_financial_statement", {"ticker": TICKER, "statement": "cashflow"}
    )


# ── Stock and market tools (yfinance fixture) ───────────────────────────────

_DATES = pd.bdate_range(end="2026-11-27", periods=600)


def _bars(n: int) -> pd.DataFrame:
    closes = [100 + 10 * math.sin(i / 15) + i * 0.05 for i in range(n)]
    return pd.DataFrame(
        {"Open": closes, "High": [c + 1 for c in closes], "Low": [c - 1 for c in closes],
         "Close": closes, "Volume": 1_000_000},
        index=_DATES[-n:],
    )


class _FakeYfTicker:
    """yfinance ``Ticker`` at the external-API boundary: the same daily
    history for any symbol, period and interval; ``created`` records symbols."""

    created: list[str] = []
    empty = False
    unavailable: frozenset[str] = frozenset()  # symbols with no history
    empty_intervals: frozenset[str] = frozenset()  # bar intervals with no history
    outage: Exception | None = None  # raised by every history call

    def __init__(self, symbol: str):
        type(self).created.append(symbol)
        self.symbol = symbol
        self.info = {"regularMarketPrice": 130.0, "regularMarketPreviousClose": 129.0}
        self.fast_info: dict = {}

    def history(self, period: str = "1mo", interval: str = "1d", **_kwargs) -> pd.DataFrame:
        if self.outage is not None:
            raise self.outage
        missing = self.empty or self.symbol in self.unavailable or interval in self.empty_intervals
        return _bars(0 if missing else 600)


@pytest.fixture
def fake_yfinance(monkeypatch):
    monkeypatch.setattr("yfinance.Ticker", _FakeYfTicker)
    monkeypatch.setattr(_FakeYfTicker, "created", [])
    return _FakeYfTicker


@pytest.mark.parametrize(("name", "heading"), [
    ("get_technical_analysis", "Technical Analysis for TSTC"),
    ("get_price_patterns", "TSTC"),
    ("get_multi_timeframe_analysis", "Multi-Timeframe Analysis for TSTC"),
])
async def test_stock_tools_return_their_analysis(name, heading, fake_yfinance):
    text = _text(await _ok(name, {"ticker": "tstc"}))

    assert heading in text
    assert fake_yfinance.created and set(fake_yfinance.created) == {TICKER}


async def test_a_ticker_with_no_price_data_is_a_tool_error(fake_yfinance, monkeypatch):
    monkeypatch.setattr(_FakeYfTicker, "empty", True)

    assert "No historical price data available for TSTC" in await _error(
        "get_technical_analysis", {"ticker": TICKER}
    )


@pytest.mark.parametrize(("attr", "value"), [
    ("empty", True),
    ("outage", ConnectionError("Yahoo Finance returned 503")),
], ids=["no-bars", "errors"])
async def test_multi_timeframe_with_no_data_on_any_timeframe_is_a_tool_error(attr, value, fake_yfinance, monkeypatch):
    monkeypatch.setattr(_FakeYfTicker, attr, value)

    assert "No price data for TSTC on any timeframe" in await _error(
        "get_multi_timeframe_analysis", {"ticker": TICKER}
    )


async def test_multi_timeframe_with_some_timeframes_missing_still_reports_the_rest(fake_yfinance, monkeypatch):
    monkeypatch.setattr(_FakeYfTicker, "empty_intervals", frozenset({"1h"}))

    text = _text(await _ok("get_multi_timeframe_analysis", {"ticker": TICKER}))

    assert "DAILY (600 bars):" in text and "WEEKLY (600 bars):" in text
    assert "1HR: No data available" in text


async def test_market_overview_lists_the_indices(fake_yfinance):
    text = _text(await _ok("get_market_overview"))

    assert "S&P 500 (^GSPC):" in text and "VIX" in text


async def test_market_overview_with_some_indices_missing_still_lists_the_rest(fake_yfinance, monkeypatch):
    monkeypatch.setattr(_FakeYfTicker, "unavailable", frozenset({"^IXIC", "^VIX"}))

    text = _text(await _ok("get_market_overview"))

    assert "S&P 500 (^GSPC):" in text and "Dow Jones (^DJI):" in text
    assert "Nasdaq: Data unavailable" in text and "VIX: Data unavailable" in text


async def test_market_overview_with_no_index_data_is_a_tool_error(fake_yfinance, monkeypatch):
    monkeypatch.setattr(_FakeYfTicker, "empty", True)

    assert "No market data" in await _error("get_market_overview")
