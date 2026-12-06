"""The ``analyst-agent`` MCP server: SEC filing sections, XBRL statements,
figure checks, section changes, 8-Ks, cached analyses and technical / market
data, over stdio.

The client's model does the reasoning; nothing here calls an LLM or needs a
provider key. SEC tools need ``SEC_HEADER`` ("Name email@example.com"), set
as edgartools' identity once at startup (``main``). ``DB_PATH`` points at the
app's SQLite file for ``get_cached_analysis``, which opens it read-only and
never modifies it (SQLite may create -wal/-shm files beside a WAL database).

Every tool validates its arguments before any lookup, and bad input, unknown
companies and missing data come back as one-line MCP tool errors (a market
overview missing only some indices is still a result, listing the gaps).
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Any

import anyio
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.stdio import stdio_server
from mcp.types import ToolAnnotations
from pydantic import Field

from agents.mcp_server.paging import PAGE_CHARS, page
from agents.sec_workflow.analysis_cache import FilingRef, _iso_utc, get_retriever, latest_filings
from agents.sec_workflow.get_SEC_data import _TENK_ITEM_KEYS, _TENQ_ITEM_KEYS
from agents.sec_workflow.section_changes import SECTION_CHANGE_ITEMS, filing_changes, format_changes
from agents.sec_workflow.statement_facts import filing_facts
from agents.technical_workflow.multi_timeframe import MultiTimeframeAnalyzer
from agents.tools.market_tools import _tool_market_overview
from agents.tools.sec_tools import _tool_statement
from agents.tools.stock_tools import (
    _tool_detect_patterns,
    _tool_multi_timeframe_analysis,
    _tool_technical_analysis,
)
from agents.tools.tool_args import SecSectionArgs
from agents.verification import check_figures, company_names, has_candidates
from api import db
from api.validators import TICKER_RE

logger = logging.getLogger(__name__)

SERVER_NAME = "analyst-agent"

SECTION_ITEMS: dict[str, tuple[str, ...]] = {
    "10-K": tuple(_TENK_ITEM_KEYS),
    "10-Q": tuple(_TENQ_ITEM_KEYS),
    # SECDataRetrieval._get_twentyf_section's named accessors.
    "20-F": ("1", "1A", "7"),
}

STATEMENTS: dict[str, str] = {
    "income": "income statement",
    "balance": "balance sheet",
    "cashflow": "cash flow statement",
}

# analysis_type -> the form its filing_analyses rows are keyed under (as
# agents/tools/sec_tools.py and api/routes/company.py store them).
ANALYSIS_FORMS: dict[str, str] = {
    "risk_10k": "10-K", "risk_10q": "10-Q",
    "mda_10k": "10-K", "mda_10q": "10-Q",
    "balance": "10-K", "balance_10q": "10-Q",
    "earnings": "8-K", "event": "8-K",
    "business": "10-K", "cybersecurity": "10-K", "legal": "10-K", "market_risk": "10-K",
    "income_stmt": "10-K", "cashflow": "10-K",
}

# analysis_type -> the tool call that reads its source, for a cache miss.
_SOURCE_CALLS: dict[str, str] = {
    "risk_10k": "get_filing_section(ticker='{t}', form='10-K', item='1A')",
    "risk_10q": "get_filing_section(ticker='{t}', form='10-Q', item='1A')",
    "mda_10k": "get_filing_section(ticker='{t}', form='10-K', item='7')",
    "mda_10q": "get_filing_section(ticker='{t}', form='10-Q', item='2')",
    "business": "get_filing_section(ticker='{t}', form='10-K', item='1')",
    "cybersecurity": "get_filing_section(ticker='{t}', form='10-K', item='1C')",
    "legal": "get_filing_section(ticker='{t}', form='10-K', item='3')",
    "market_risk": "get_filing_section(ticker='{t}', form='10-K', item='7A')",
    "balance": "get_financial_statement(ticker='{t}', statement='balance')",
    "balance_10q": "get_financial_statement(ticker='{t}', statement='balance')",
    "income_stmt": "get_financial_statement(ticker='{t}', statement='income')",
    "cashflow": "get_financial_statement(ticker='{t}', statement='cashflow')",
    "earnings": "get_latest_8k(ticker='{t}')",
    "event": "get_latest_8k(ticker='{t}')",
}

# Annual analysis_type -> the 20-F item (SECTION_ITEMS["20-F"]) holding its
# source. The other annual analyses have no 20-F source among these tools.
TWENTYF_SOURCE_ITEMS: dict[str, str] = {"risk_10k": "1A", "mda_10k": "7", "business": "1"}

# Longest text verify_figures accepts (a long answer is a few thousand). The
# figure scan grows with the square of a line's length: one pass over a
# 20,000-character single line of "$1 " took 3.7 s on an Apple-silicon laptop,
# and verify_figures makes two (has_candidates, then check_figures).
MAX_VERIFY_CHARS = 20_000

_EIGHTK_ITEM_RE = re.compile(r"^\d{1,2}\.\d{2}$")
_EIGHTK_PREFIX_RE = re.compile(r"^ITEM\s*")
_ITEM_PREFIX_RE = re.compile(r"^ITEM\s+")

# "daily (1d bars over 1y), weekly (...)": the timeframes the analyzer reads.
_TIMEFRAMES = ", ".join(
    f"{name} ({spec['interval']} bars over {spec['period']})"
    for name, spec in MultiTimeframeAnalyzer.TIMEFRAMES.items()
)

_READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)
_CITES = "Results cite the filing's form, filing date and accession number; quote them with any figure you use."

Ticker = Annotated[str, Field(description="Stock ticker symbol, e.g. 'AAPL' or 'BRK-B'.")]


def _enum(description: str, values) -> Any:
    """A string argument whose schema lists ``values``; checked in the tool
    (``_choice``) so a wrong value is a one-line tool error."""
    return Field(description=description, json_schema_extra={"enum": list(values)})


# ── Validation ───────────────────────────────────────────────────────────────


def _one_line(message: Any) -> str:
    return " ".join(str(message).split())


def _ticker(raw: str) -> str:
    ticker = (raw or "").strip().upper()
    if not TICKER_RE.match(ticker):
        raise ToolError(
            f"Invalid ticker {_one_line(raw)!r}: use 1-10 letters, digits, '.' or '-' (e.g. AAPL, BRK-B)."
        )
    return ticker


def _choice(name: str, raw: str, valid) -> str:
    value = (raw or "").strip()
    for option in valid:
        if value.upper() == option.upper():
            return option
    raise ToolError(f"Unsupported {name} {_one_line(raw)!r}; valid: {', '.join(valid)}.")


def _item(form: str, raw: str, valid) -> str:
    """``raw`` as an item code of ``form`` ('Item 1a' -> '1A')."""
    item = _ITEM_PREFIX_RE.sub("", (raw or "").strip().upper())
    if item not in valid:
        raise ToolError(f"Item {_one_line(raw)!r} is not supported for {form}; valid items: {', '.join(valid)}.")
    return item


def _eightk_item(raw: str | None) -> str | None:
    """``raw`` as an 8-K item number, spelt as given or as the overview lists
    it ('Item 5.02' -> '5.02'); None when blank (the overview)."""
    given = (raw or "").strip()
    if not given:
        return None
    item = _EIGHTK_PREFIX_RE.sub("", given.upper())
    if not _EIGHTK_ITEM_RE.match(item):
        raise ToolError(f"Invalid 8-K item {_one_line(raw)!r}: use the item number, e.g. '2.02'.")
    return item


def _next_step(analysis_type: str, ticker: str, filer_form: str | None) -> str:
    """The tool call that reads ``analysis_type``'s source. ``filer_form`` is
    the form of the company's latest annual report ('10-K' or '20-F'), None
    when it wasn't looked up."""
    source = _SOURCE_CALLS[analysis_type].format(t=ticker)
    if ANALYSIS_FORMS[analysis_type] != "10-K" or filer_form == "10-K":
        return f"Read the source with {source} and analyse it yourself."
    item = TWENTYF_SOURCE_ITEMS.get(analysis_type)
    twentyf = f"get_filing_section(ticker='{ticker}', form='20-F', item='{item}')" if item else None
    if filer_form == "20-F":
        if twentyf is None:
            return (f"{ticker} files a 20-F: the source of a {analysis_type} analysis is not available for "
                    "20-F filers from these tools, so report it as unavailable.")
        return f"Read the source with {twentyf} and analyse it yourself."
    alternative = f"for a 20-F filer, {twentyf}" if twentyf else "not available for 20-F filers"
    return f"Read the source with {source} ({alternative}) and analyse it yourself."


def _filing_url(metadata: dict[str, Any]) -> str:
    """The filing's EDGAR folder (same shape as the company page's link)."""
    cik, accession = metadata.get("cik"), metadata.get("accession")
    if not cik or not accession:
        return ""
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/"


def _ref_json(ref: FilingRef) -> dict[str, str]:
    return {"form": ref.form, "filing_date": ref.filing_date, "accession": ref.accession}


def _read_cached_analysis(path: Path, key: tuple[str, str, str, str]) -> tuple[str, str | None] | None:
    """``(analysis_json, created_at)`` of the ``filing_analyses`` row for
    ``key`` (ticker, form_type, accession, analysis_type), or None. Opens
    ``path`` read-only, so it never creates, migrates or modifies the app's
    DB, though SQLite may create -wal/-shm files beside a WAL database (and
    can't read one in a directory it can't write them to). Raises
    ``sqlite3.Error`` when the file can't be read. Blocking."""
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
    try:
        return conn.execute(
            "SELECT analysis_json, created_at FROM filing_analyses "
            "WHERE ticker = ? AND form_type = ? AND accession_number = ? AND analysis_type = ?",
            key,
        ).fetchone()
    finally:
        conn.close()


# ── Server ───────────────────────────────────────────────────────────────────


def build_server() -> MCPServer:
    """The MCP server with every tool registered. No side effects: it reads
    ``SEC_HEADER`` from the environment (SEC tools refuse without it) but
    never sets the edgartools identity (``main`` does, once)."""
    sec_header = (os.environ.get("SEC_HEADER") or "").strip()
    server = MCPServer(
        SERVER_NAME,
        instructions=(
            "SEC EDGAR filings, XBRL financial statements, figure checks and price data for US-listed "
            "companies. No model runs on this server: read the sources with these tools and do the "
            "analysis yourself. Cite each figure's form, filing date and accession."
        ),
    )

    async def sec_refs(ticker: str, forms: tuple[str, ...]) -> dict[str, FilingRef | None]:
        """Point the shared retriever at EDGAR's latest ``forms`` filings
        (freshness-TTL cached) and return their refs. Tool errors for a
        missing SEC_HEADER, an unknown company or an EDGAR failure."""
        if not sec_header:
            raise ToolError(
                "SEC tools need an EDGAR identity: set SEC_HEADER to 'Name email@example.com' "
                "in this MCP server's environment and restart it."
            )
        try:
            return await latest_filings(ticker, forms)
        except ValueError as e:  # "Company not found: 'X'. Did you mean: ...?"
            raise ToolError(_one_line(e)) from e
        except Exception as e:
            raise ToolError(_one_line(f"SEC EDGAR lookup for {ticker} failed: {e}")) from e

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "Text of one item of a company's latest 10-K, 10-Q or 20-F, e.g. risk factors (10-K/10-Q/20-F "
            "item 1A), MD&A (10-K/20-F item 7, 10-Q item 2), business (10-K item 1), cybersecurity "
            "(10-K item 1C), legal proceedings (10-K item 3), market risk (10-K item 7A, 10-Q item 3). "
            f"Returns up to {PAGE_CHARS:,} characters per call with total_chars; when next_offset is not "
            "null, call again with offset=next_offset for the next page. " + _CITES + " Also returns the "
            "SEC filing URL."
        ),
    )
    async def get_filing_section(
        ticker: Ticker,
        form: Annotated[str, _enum("Filing form.", SECTION_ITEMS)],
        item: Annotated[str, Field(description="Item code, e.g. '1A', '7', '2'.")],
        offset: Annotated[int, Field(description="Character offset to read from (a previous next_offset).")] = 0,
    ) -> dict[str, Any]:
        ticker = _ticker(ticker)
        form = _choice("form", form, SECTION_ITEMS)
        item = _item(form, item, SECTION_ITEMS[form])
        await sec_refs(ticker, (form,))
        retriever = await asyncio.to_thread(get_retriever, ticker)
        section = await asyncio.to_thread(retriever.get_section, form, item)
        if not section.get("found"):
            raise ToolError(_one_line(f"{ticker} {form} Item {item} not available: {section.get('text', '')}"))
        try:
            p = page(section["text"], offset)
        except ValueError as e:
            raise ToolError(_one_line(e)) from e
        meta = section.get("metadata") or {}
        return {
            "ticker": ticker,
            "form": meta.get("form", form),
            "item": item,
            "filing_date": meta.get("filing_date"),
            "accession": meta.get("accession"),
            "period_of_report": meta.get("period_of_report"),
            "url": _filing_url(meta),
            "offset": p.offset,
            "total_chars": p.total_chars,
            "next_offset": p.next_offset,
            "text": p.text,
        }

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "Face financial statement (income, balance or cashflow) from the XBRL data of the company's "
            "latest 10-K and 10-Q: every line with its exact USD value per fiscal period, signed as the "
            "filing presents it. Each filing's block starts with its form and accession. Quote these "
            "figures with their period."
        ),
    )
    async def get_financial_statement(
        ticker: Ticker,
        statement: Annotated[str, _enum("Which statement.", STATEMENTS)],
    ) -> str:
        ticker = _ticker(ticker)
        statement = _choice("statement", statement, STATEMENTS)
        await sec_refs(ticker, ("10-K", "10-Q"))
        title = STATEMENTS[statement]
        text = await _tool_statement(ticker, statement, title)
        if text.startswith(("Failed to", "No ")):
            raise ToolError(_one_line(text))
        return text

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "Check the dollar figures in a text you wrote about a company against the XBRL statements of "
            "its latest 10-K and 10-Q. Returns one entry per checkable figure: status ('verified' or "
            "'mismatch'), text (the figure as stated, at text[start:end]), filing_value (USD), "
            "fiscal_period, concept, label, form and accession. Figures that can't be matched to a "
            "statement line and period safely, or that are attributed to another company, get no "
            "entry. checked_against lists the filings (form, filing date, accession)."
        ),
    )
    async def verify_figures(
        ticker: Ticker,
        text: Annotated[str, Field(description="The text whose figures to check, e.g. your draft answer.")],
    ) -> dict[str, Any]:
        ticker = _ticker(ticker)
        if not (text or "").strip():
            raise ToolError("text is empty: pass the text whose figures to check.")
        if len(text) > MAX_VERIFY_CHARS:
            raise ToolError(
                f"text is {len(text):,} characters; the limit is {MAX_VERIFY_CHARS:,}: verify the text in parts."
            )
        refs = await sec_refs(ticker, ("10-K", "10-Q"))
        checked_against = [_ref_json(ref) for ref in refs.values() if ref is not None]

        def check() -> dict[str, Any]:
            # CPU-bound scans and edgartools reads: off the event loop, so
            # other tool calls keep being served meanwhile.
            if not has_candidates(text):
                return {"checks": [], "note": "The text has no statement figures to check."}
            facts = filing_facts(ticker)
            names = company_names(ticker, get_retriever(ticker).company.name) if facts else ()
            checked: dict[str, Any] = {
                "checks": [c.to_json() for c in check_figures(text, facts, entity_names=names)],
            }
            if not facts:
                checked["note"] = f"No XBRL statement facts in {ticker}'s latest 10-K or 10-Q; nothing was checked."
            return checked

        return {"ticker": ticker, "checked_against": checked_against, **await asyncio.to_thread(check)}

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "What changed in a 10-K or 10-Q section since the previous filing of that form: passages "
            "added, removed and modified (before/after), compared paragraph by paragraph without any "
            "model. Supports 10-K items 1A (risk factors) and 7 (MD&A), 10-Q items 1A and 2 (MD&A). "
            "Starts with both filings' form, filing date and accession and the change counts; bounded "
            "to about 12,000 characters, with a count of changes not shown."
        ),
    )
    async def get_section_changes(
        ticker: Ticker,
        form: Annotated[str, _enum("Filing form.", SECTION_CHANGE_ITEMS)] = "10-K",
        item: Annotated[str, Field(description="Item code: '1A' or '7' for 10-K, '1A' or '2' for 10-Q.")] = "1A",
    ) -> str:
        ticker = _ticker(ticker)
        # The chat tool's spellings: '10k' -> '10-K', 'Item1A' -> '1A', blank -> default.
        args = SecSectionArgs(form=form, item=item)
        form = _choice("form", args.form, SECTION_CHANGE_ITEMS)
        item = _item(form, args.item, SECTION_CHANGE_ITEMS[form])
        await sec_refs(ticker, (form,))
        try:
            result = await asyncio.to_thread(filing_changes, ticker, form, item)
        except ValueError as e:
            raise ToolError(_one_line(e)) from e
        if not result.get("found"):
            raise ToolError(_one_line(f"No changes to compare for {ticker} {form} Item {item}: {result['reason']}"))
        return format_changes(result)

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "The company's latest 8-K (current report). Without item: its overview (items filed, event "
            "type, date of report, whether it carries an earnings release, and a summary). With item "
            "(e.g. '2.02' results of operations, '5.02' officer/director changes, '1.01' material "
            f"agreements; '5.02' or 'Item 5.02'): that item's text, up to {PAGE_CHARS:,} characters per "
            "call with total_chars; when next_offset is not null, call again with the same item and "
            "offset=next_offset for the next page. " + _CITES + " Also returns the SEC filing URL."
        ),
    )
    async def get_latest_8k(
        ticker: Ticker,
        item: Annotated[str | None, Field(description="8-K item number, e.g. '2.02'; omit for the overview.")] = None,
        offset: Annotated[int, Field(
            description="Character offset in the item's text to read from (a previous next_offset).",
        )] = 0,
    ) -> dict[str, Any]:
        ticker = _ticker(ticker)
        item = _eightk_item(item)
        if item is None and offset:
            raise ToolError("offset pages an item's text: pass the item too, or omit offset for the overview.")
        await sec_refs(ticker, ("8-K",))
        retriever = await asyncio.to_thread(get_retriever, ticker)
        try:
            report = await asyncio.to_thread(retriever.latest_8k)
        except Exception as e:
            raise ToolError(_one_line(f"No 8-K available for {ticker}: {e}")) from e
        overview = await asyncio.to_thread(report.get_8k_overview)
        if not overview.get("found"):
            raise ToolError(_one_line(overview.get("text") or f"No 8-K available for {ticker}."))
        meta = overview.get("metadata") or {}
        result: dict[str, Any] = {
            "ticker": ticker,
            "form": meta.get("form", "8-K"),
            "filing_date": meta.get("filing_date"),
            "accession": meta.get("accession"),
            "url": _filing_url(meta),
            "date_of_report": str(overview.get("date_of_report") or ""),
            "items": list(overview.get("items") or []),
            "content_type": overview.get("content_type"),
            "has_earnings": bool(overview.get("has_earnings")),
        }
        if item is None:
            result["text"] = overview.get("context", "")
            return result
        read = await asyncio.to_thread(report.get_8k_item, item)
        if not read.get("found"):
            listed = ", ".join(result["items"]) or "none"
            raise ToolError(f"Item {item} is not in {ticker}'s latest 8-K (its items: {listed}).")
        try:
            p = page(read["text"], offset)
        except ValueError as e:
            raise ToolError(_one_line(e)) from e
        return {
            **result,
            "item": item,
            "offset": p.offset,
            "total_chars": p.total_chars,
            "next_offset": p.next_offset,
            "text": p.text,
        }

    async def stock_text(fn, raw_ticker: str) -> str:
        ticker = _ticker(raw_ticker)
        text = await asyncio.to_thread(fn, ticker)
        if text.startswith(("Failed to", "No historical price data")):
            raise ToolError(_one_line(text))
        return text

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "Technical indicators from a year of daily prices (Yahoo Finance): live price, 5/10/20/50/200-day "
            "moving averages and the 50/200 trend, RSI(14), MACD, Bollinger Bands and volatility (daily, "
            "annualized, max drawdown)."
        ),
    )
    async def get_technical_analysis(ticker: Ticker) -> str:
        return await stock_text(_tool_technical_analysis, ticker)

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "Chart patterns detected in a year of daily prices (Yahoo Finance), e.g. double tops/bottoms, "
            "head and shoulders, golden/death crosses and RSI divergences, each with direction, "
            "confidence, status and price levels."
        ),
    )
    async def get_price_patterns(ticker: Ticker) -> str:
        return await stock_text(_tool_detect_patterns, ticker)

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            f"Trend, RSI and MACD per timeframe from Yahoo Finance prices: {_TIMEFRAMES}; conflicts "
            "between timeframes, and an overall bias with confidence."
        ),
    )
    async def get_multi_timeframe_analysis(ticker: Ticker) -> str:
        ticker = _ticker(ticker)
        text = await stock_text(_tool_multi_timeframe_analysis, ticker)
        # Each timeframe with bars has a "NAME (N bars):" heading; a partial
        # analysis is still useful, a bias computed from no data is not.
        names = MultiTimeframeAnalyzer.TIMEFRAMES
        if not any(f"\n{name.upper()} (" in text for name in names):
            raise ToolError(f"No price data for {ticker} on any timeframe ({', '.join(names)}) from Yahoo Finance.")
        return text

    @server.tool(
        annotations=_READ_ONLY,
        description="Current level and daily change of the S&P 500, Nasdaq, Dow Jones and VIX (Yahoo Finance).",
    )
    async def get_market_overview() -> str:
        text = await asyncio.to_thread(_tool_market_overview)
        # Each index that loaded has a "Level:" line; a partial overview is
        # still useful, an overview of failures is not.
        if "Level:" not in text:
            raise ToolError("No market data: Yahoo Finance returned nothing for the S&P 500, Nasdaq, Dow Jones or VIX.")
        return text

    @server.tool(
        annotations=_READ_ONLY,
        description=(
            "A filing analysis this project already generated and stored locally for the company's "
            "latest filing (never generates one). analysis_type picks the analysis and with it the form: "
            "risk_10k/mda_10k/balance/business/cybersecurity/legal/market_risk/income_stmt/cashflow "
            "(10-K), risk_10q/mda_10q/balance_10q (10-Q), earnings/event (8-K). A hit returns the "
            "analysis with the filing's form, filing date, accession and analyzed_at. Otherwise "
            "cached is false and next_step names the tool that reads the source, e.g. get_filing_section. "
            "Reads the SQLite file at this server's DB_PATH, which must point at the analyst-agent app's "
            "database (a packaged install's default path holds no cache: then every call answers "
            "'No local analysis cache' at once). Never modifies that database."
        ),
    )
    async def get_cached_analysis(
        ticker: Ticker,
        analysis_type: Annotated[str, _enum("Which analysis.", ANALYSIS_FORMS)],
    ) -> dict[str, Any]:
        ticker = _ticker(ticker)
        analysis_type = _choice("analysis_type", analysis_type, ANALYSIS_FORMS)
        form = ANALYSIS_FORMS[analysis_type]

        def not_cached(reason: str, filer_form: str | None = None) -> dict[str, Any]:
            return {
                "cached": False,
                "ticker": ticker,
                "analysis_type": analysis_type,
                "reason": reason,
                "next_step": _next_step(analysis_type, ticker, filer_form),
            }

        # The cache file first, before any EDGAR lookup (or SEC_HEADER check):
        # without one (a plugin install) the answer is immediate. Read only:
        # never create the app's DB.
        path = db.DB_PATH
        try:
            path = path.resolve()
            present = path.exists()
        except OSError as e:
            return not_cached(_one_line(f"cache unreadable: {e} ({path})"))
        if not present:
            return not_cached(f"No local analysis cache at {path}.")
        # 20-F filers' annual analyses are stored under the 10-K key.
        forms = ("10-K", "20-F") if form == "10-K" else (form,)
        refs = await sec_refs(ticker, forms)
        ref = refs[form]
        if ref is None and refs.get("20-F") is not None:
            ref = refs["20-F"]
        if ref is None:
            return not_cached(f"{ticker} has no {form} filing.")
        # Keyed by the latest filing's accession: an analysis of an older
        # filing is a miss.
        key = (ticker, form, ref.accession, analysis_type)
        try:
            row = await asyncio.to_thread(_read_cached_analysis, path, key)
            analysis = json.loads(row[0]) if row else None
        except (sqlite3.Error, ValueError, TypeError) as e:
            return not_cached(_one_line(f"cache unreadable: {e} ({path})"), ref.form)
        if row is None:
            return not_cached(
                f"No stored {analysis_type} analysis of {ticker}'s latest {ref.form} "
                f"(filed {ref.filing_date}, accession {ref.accession}).",
                ref.form,
            )
        return {
            "cached": True,
            "ticker": ticker,
            "analysis_type": analysis_type,
            "form": ref.form,
            "filing_date": ref.filing_date,
            "accession": ref.accession,
            "analyzed_at": _iso_utc(row[1]),
            "analysis": analysis,
        }

    return server


def set_sec_identity() -> str | None:
    """Set edgartools' process-global identity from ``SEC_HEADER``, once at
    startup (never per call). Returns the header, or None when unset."""
    header = (os.environ.get("SEC_HEADER") or "").strip()
    if not header:
        logger.warning("SEC_HEADER is unset: SEC tools will refuse until it is set")
        return None
    import edgar

    edgar.set_identity(header)
    return header


def _divert_stdout() -> int:
    """Keep the MCP wire (fd 1) on a private descriptor and point fd 1 and
    ``sys.stdout`` at stderr for the rest of the process, so a ``print()`` in
    the data layer, a C-level write or a child's output never reaches the
    wire, not even when a buffered print is flushed at exit. Returns the
    wire's descriptor (not inherited by child processes)."""
    wire = os.dup(1)
    os.dup2(2, 1)
    if sys.stdout is not None:
        sys.stdout.flush()  # anything buffered so far now lands on stderr
    sys.stdout = sys.stderr
    return wire


async def _serve_stdio(server: MCPServer, wire_fd: int) -> None:
    """``MCPServer.run_stdio_async``, writing the protocol to ``wire_fd``
    instead of ``sys.stdout``. MCPServer (mcp 2.3.0) has no public run over
    given streams, hence its low-level server."""
    wire = io.TextIOWrapper(os.fdopen(wire_fd, "wb"), encoding="utf-8")
    async with stdio_server(stdout=anyio.wrap_file(wire)) as (read_stream, write_stream):
        lowlevel = server._lowlevel_server
        await lowlevel.run(read_stream, write_stream, lowlevel.create_initialization_options())


def main() -> None:
    """``analyst-mcp``: run the server on stdio. stdout carries only the
    protocol; everything else written to it, and the logs, go to stderr."""
    wire = _divert_stdout()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    set_sec_identity()
    anyio.run(_serve_stdio, build_server(), wire)
