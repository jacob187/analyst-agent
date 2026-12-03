"""Tavily research tools for deep web research on companies and financial topics."""

import asyncio
import contextvars
import hashlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Awaitable, Callable, Optional

from cachetools import TTLCache
from langchain_core.tools import StructuredTool, ToolException
from langchain_tavily import TavilySearch
from tavily import TavilyClient

from agents.tools.tool_args import NoArgs, QueryArgs

# Bounded research cache: 15-min TTL matches briefing-cache convention.
_research_cache: TTLCache = TTLCache(maxsize=256, ttl=900)

# Tavily deep-research polling configuration.
_RESEARCH_POLL_INTERVAL_SECONDS = 2.0
_RESEARCH_MAX_POLLS = 30

# Per-call wall-clock cap on a Tavily request, timed from when the call starts
# running (not from when it was queued). langchain-tavily's underlying
# requests.post() has no timeout argument, so we enforce one externally with
# asyncio.wait_for. A hung Tavily request returns None to the caller (treated
# as a soft failure) instead of blocking the tool for the full OS-level socket
# timeout.
_TAVILY_PER_CALL_TIMEOUT_SECONDS = 10

# Every Tavily call (searches, deep-research start and polls) runs on this
# pool. Timed-out requests can't be killed, so their threads linger until the
# socket gives up; here they can't starve the loop's shared default executor
# (auth, planner, SEC and chart work), and at worst make research tools
# soft-fail. Sized well above normal concurrent research so healthy calls
# rarely queue.
_TAVILY_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="tavily")

# Longest a call waits for a free pool thread — only when stalled calls hold
# all of them — before soft-failing without running.
_TAVILY_QUEUE_TIMEOUT_SECONDS = 10

# Awaited before each billed search after the first (free-trial meter).
ChargeFn = Callable[[], Awaitable[bool]]


async def _run_tavily(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Optional[Any]:
    """``fn(*args, **kwargs)`` (a blocking Tavily call) on ``_TAVILY_POOL``.

    Returns the result, or None when the call didn't get a thread within
    ``_TAVILY_QUEUE_TIMEOUT_SECONDS`` (it never runs) or didn't finish within
    ``_TAVILY_PER_CALL_TIMEOUT_SECONDS`` of starting (its thread is detached,
    not killed). Exceptions from ``fn`` propagate.
    """
    loop = asyncio.get_running_loop()
    # to_thread copies the context (tracing/callback vars); keep that here.
    ctx = contextvars.copy_context()
    started = asyncio.Event()

    def call() -> Any:
        loop.call_soon_threadsafe(started.set)
        return ctx.run(fn, *args, **kwargs)

    submitted = _TAVILY_POOL.submit(call)
    try:
        await asyncio.wait_for(started.wait(), _TAVILY_QUEUE_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        # Cancelled right here (not a loop tick later via a wrapper), so a
        # still-queued call never runs.
        submitted.cancel()
        return None
    try:
        return await asyncio.wait_for(
            asyncio.wrap_future(submitted), _TAVILY_PER_CALL_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        return None


def _get_cache_key(ticker: str, query: str) -> str:
    """Generate a stable cache key for research results.

    Uses sha1 over the encoded query so keys are reproducible across process
    restarts (Python's builtin hash() is salted per process via PYTHONHASHSEED).
    Truncated to 16 hex chars — ample collision resistance for a per-process cache.
    """
    digest = hashlib.sha1(query.encode("utf-8")).hexdigest()[:16]
    return f"{ticker}_{digest}"


async def _tool_tavily_search(
    ticker: str, query: str, tavily_api_key: str, search_depth: str = "advanced"
) -> str:
    """
    Perform a Tavily web search for company-related information.

    Args:
        ticker: Company ticker symbol
        query: Search query
        tavily_api_key: Tavily API key
        search_depth: "basic" for quick search, "advanced" for comprehensive
    """
    try:
        search = TavilySearch(
            tavily_api_key=tavily_api_key,
            max_results=5,
            search_depth=search_depth,
            include_answer=True,
        )

        # Enhance query with company context
        enhanced_query = f"{ticker} company {query}"
        result = await _run_tavily(search.invoke, {"query": enhanced_query})

        if result is None:
            return "Failed to perform web search: Tavily timed out"
        if isinstance(result, str):
            return result
        elif isinstance(result, dict):
            if "error" in result:
                return f"Failed to perform web search: {result['error']}"
            answer = result.get("answer", "")
            results = result.get("results", [])

            output_lines = []
            if answer:
                output_lines.append(f"Summary: {answer}\n")

            output_lines.append("Sources:")
            for i, r in enumerate(results[:5], 1):
                title = r.get("title", "No title")
                url = r.get("url", "")
                content = r.get("content", "")[:200]
                output_lines.append(f"\n{i}. {title}")
                output_lines.append(f"   URL: {url}")
                output_lines.append(f"   {content}...")

            return "\n".join(output_lines)
        else:
            return str(result)

    except Exception as e:
        return f"Failed to perform web search: {e}"


def _format_research_result(ticker: str, topic: str, result: dict) -> str:
    content = result.get("content", "")
    sources = result.get("sources", [])

    output_lines = [f"Deep Research Report: {ticker} - {topic}", "=" * 60, "", content]

    if sources:
        output_lines.extend(["", "Sources:", "-" * 40])
        for i, source in enumerate(sources[:10], 1):
            output_lines.append(f"{i}. {source.get('title', 'No title')}")
            output_lines.append(f"   {source.get('url', '')}")

    return "\n".join(output_lines)


async def _tool_tavily_research_async(
    ticker: str,
    topic: str,
    tavily_api_key: str,
) -> str:
    """Deep research via the Tavily research endpoint.

    The endpoint returns a request_id immediately and then requires the
    caller to poll until status=="completed" (or "failed"). The loop awaits
    between polls so neither the event loop nor the thread pool is pinned for
    other tools (charts, briefing, SEC analysis).

    HTTP calls themselves stay sync, run on the Tavily pool via `_run_tavily`,
    since the Tavily SDK does not expose async methods. A poll that times out
    counts as still in progress.
    """
    cache_key = _get_cache_key(ticker, topic)

    if cache_key in _research_cache:
        cached = _research_cache[cache_key]
        return f"[Cached Research]\n\n{cached.get('content', 'No content')}"

    try:
        client = TavilyClient(api_key=tavily_api_key)
        research_query = f"Comprehensive analysis of {ticker}: {topic}"

        response = await _run_tavily(client.research, input=research_query)
        if response is None:
            return "Failed to initiate deep research: Tavily timed out"
        request_id = response.get("request_id")

        if not request_id:
            return "Failed to initiate deep research: no request_id returned"

        for _ in range(_RESEARCH_MAX_POLLS):
            result = await _run_tavily(client.get_research, request_id) or {}
            status = result.get("status", "")

            if status == "completed":
                result_text = _format_research_result(ticker, topic, result)
                sources = result.get("sources", [])
                _research_cache[cache_key] = {"content": result_text, "sources": len(sources)}
                return result_text

            if status == "failed":
                return f"Deep research failed: {result.get('error', 'Unknown error')}"

            await asyncio.sleep(_RESEARCH_POLL_INTERVAL_SECONDS)

        return "Deep research timed out. Please try again."

    except Exception as e:
        return f"Failed to perform deep research: {e}"


async def _tool_company_news(
    ticker: str,
    tavily_api_key: str,
    search_depth: str = "advanced",
    allow_retry: ChargeFn | None = None,
) -> str:
    """
    Get recent news and developments for a company.

    Args:
        ticker: Company ticker symbol
        tavily_api_key: Tavily API key
        allow_retry: Search meter, called before the week-range fallback
            since that's a second billed search. False skips the fallback.
    """
    try:
        query = f"{ticker} stock latest news developments"

        # Freshness: day-first, fall back to week so quiet days still return
        # something. Without time_range Tavily ranks purely by relevance and
        # cheerfully returns week-old "top" articles.
        # Each call goes through _run_tavily so a hung Tavily endpoint can't
        # pin the agent step.
        result: dict | str | None = None
        for time_range in ("day", "week"):
            if time_range == "week" and allow_retry and not await allow_retry():
                return SEARCH_LIMIT_REACHED
            search = TavilySearch(
                tavily_api_key=tavily_api_key,
                max_results=7,
                search_depth=search_depth,
                include_answer=True,
                topic="news",
                time_range=time_range,
            )
            try:
                result = await _run_tavily(search.invoke, {"query": query})
            except ToolException:
                # langchain_tavily raises on zero results rather than returning them.
                result = {"results": []}
            if isinstance(result, dict) and ("error" in result or result.get("results")):
                break
        if result is None:
            return f"News retrieval timed out for {ticker}."

        if isinstance(result, str):
            return result
        elif isinstance(result, dict):
            if "error" in result:
                return f"Failed to retrieve news: {result['error']}"
            answer = result.get("answer", "")
            results = result.get("results", [])
            if not results:
                return f"No news found for {ticker} in the past week."

            output_lines = [f"Recent News for {ticker}:", "=" * 50, ""]

            if answer:
                output_lines.append(f"Summary: {answer}\n")

            for i, r in enumerate(results[:7], 1):
                title = r.get("title", "No title")
                url = r.get("url", "")
                published = r.get("published_date", "")
                output_lines.append(f"{i}. {title}")
                if published:
                    output_lines.append(f"   Date: {published}")
                output_lines.append(f"   URL: {url}")
                output_lines.append("")

            return "\n".join(output_lines)
        else:
            return str(result)

    except Exception as e:
        return f"Failed to retrieve news: {e}"


async def _tool_competitor_analysis(ticker: str, tavily_api_key: str, search_depth: str = "advanced") -> str:
    """
    Research competitors and market positioning for a company.

    Args:
        ticker: Company ticker symbol
        tavily_api_key: Tavily API key
    """
    try:
        search = TavilySearch(
            tavily_api_key=tavily_api_key,
            max_results=10,
            search_depth=search_depth,
            include_answer=True,
        )

        query = f"{ticker} competitors market share industry analysis comparison"
        result = await _run_tavily(search.invoke, {"query": query})

        if result is None:
            return "Failed to analyze competitors: Tavily timed out"
        if isinstance(result, str):
            return result
        elif isinstance(result, dict):
            if "error" in result:
                return f"Failed to analyze competitors: {result['error']}"
            answer = result.get("answer", "")
            results = result.get("results", [])

            output_lines = [
                f"Competitor Analysis for {ticker}:",
                "=" * 50,
                "",
            ]

            if answer:
                output_lines.append("Market Position Summary:")
                output_lines.append("-" * 30)
                output_lines.append(answer)
                output_lines.append("")

            output_lines.append("Research Sources:")
            output_lines.append("-" * 30)
            for i, r in enumerate(results[:5], 1):
                title = r.get("title", "No title")
                content = r.get("content", "")[:200]
                output_lines.append(f"\n{i}. {title}")
                output_lines.append(f"   {content}...")

            return "\n".join(output_lines)
        else:
            return str(result)

    except Exception as e:
        return f"Failed to analyze competitors: {e}"


async def _tool_industry_trends(ticker: str, tavily_api_key: str, search_depth: str = "advanced") -> str:
    """
    Research industry trends and outlook relevant to the company.

    Args:
        ticker: Company ticker symbol
        tavily_api_key: Tavily API key
    """
    try:
        search = TavilySearch(
            tavily_api_key=tavily_api_key,
            max_results=8,
            search_depth=search_depth,
            include_answer=True,
        )

        query = f"{ticker} industry trends outlook forecast market analysis 2025"
        result = await _run_tavily(search.invoke, {"query": query})

        if result is None:
            return "Failed to analyze industry trends: Tavily timed out"
        if isinstance(result, str):
            return result
        elif isinstance(result, dict):
            if "error" in result:
                return f"Failed to analyze industry trends: {result['error']}"
            answer = result.get("answer", "")
            results = result.get("results", [])

            output_lines = [
                f"Industry Trends & Outlook for {ticker}:",
                "=" * 50,
                "",
            ]

            if answer:
                output_lines.append("Industry Overview:")
                output_lines.append("-" * 30)
                output_lines.append(answer)
                output_lines.append("")

            output_lines.append("Key Sources:")
            output_lines.append("-" * 30)
            for i, r in enumerate(results[:5], 1):
                title = r.get("title", "No title")
                content = r.get("content", "")[:200]
                output_lines.append(f"\n{i}. {title}")
                output_lines.append(f"   {content}...")

            return "\n".join(output_lines)
        else:
            return str(result)

    except Exception as e:
        return f"Failed to analyze industry trends: {e}"


SEARCH_LIMIT_REACHED = (
    "Web research is unavailable: today's web search limit is reached. "
    "Answer from SEC filings and market data instead."
)


async def _metered_search(
    ticker: str,
    name: str,
    query: str,
    func: Callable[[str, ChargeFn | None], Awaitable[str]],
    search_budget: ChargeFn,
) -> str:
    # Cache before charging so repeat demo questions (same ticker + tool +
    # query) cost neither a Tavily credit nor a unit of the trial allowance.
    cache_key = _get_cache_key(ticker, f"trial:{name}:{query}")
    if cache_key in _research_cache:
        return _research_cache[cache_key]
    if not await search_budget():
        return SEARCH_LIMIT_REACHED

    result = await func(query, search_budget)
    # Error strings aren't cached — that would pin a transient failure for the TTL.
    if not result.startswith(("Failed", "News retrieval timed out", SEARCH_LIMIT_REACHED)):
        _research_cache[cache_key] = result
    return result


def create_research_tools(
    ticker: str,
    tavily_api_key: str,
    search_budget: ChargeFn | None = None,
) -> list[StructuredTool]:
    """
    Create Tavily research tools bound to a specific ticker.

    Every tool is async-only (``coroutine=``): invoke with ``ainvoke``. Blocking
    Tavily calls run on the bounded Tavily pool (``_run_tavily``).

    Args:
        ticker: Company ticker symbol
        tavily_api_key: Tavily API key
        search_budget: Metered mode, for searches on the operator's key (the
            anonymous free trial, or a signed-in user). Awaited before each uncached search;
            False means today's allowance is spent. Every search drops to
            "basic" depth (1 credit instead of 2), and deep_research — 4-250
            credits per call — is served by a basic web search under the same
            name, so plans that reference it still resolve.

    Returns:
        List of LangChain StructuredTool objects for research
    """
    depth = "basic" if search_budget else "advanced"
    # Each entry: (query, charge_retry) -> formatted result. charge_retry is the
    # trial meter, awaited before a billed second search; None outside trial mode.
    searches: dict[str, Callable[[str, ChargeFn | None], Awaitable[str]]] = {
        "web_search": lambda query, charge: _tool_tavily_search(
            ticker, query, tavily_api_key, depth
        ),
        "deep_research": (
            (lambda topic, charge: _tool_tavily_search(ticker, topic, tavily_api_key, depth))
            if search_budget
            else (lambda topic, charge: _tool_tavily_research_async(ticker, topic, tavily_api_key))
        ),
        "get_company_news": lambda query, charge: _tool_company_news(
            ticker, tavily_api_key, depth, charge
        ),
        "analyze_competitors": lambda query, charge: _tool_competitor_analysis(
            ticker, tavily_api_key, depth
        ),
        "get_industry_trends": lambda query, charge: _tool_industry_trends(
            ticker, tavily_api_key, depth
        ),
    }
    descriptions = {
        "web_search": (
            "Search the web for current information about the company. "
            "Use this for general queries, recent events, or fact-checking. "
            "Input should be a search query string."
        ),
        "deep_research": (
            "Perform comprehensive deep research on a specific topic about the company. "
            "Use this for in-depth analysis, complex questions, or topics requiring multiple sources. "
            "Input should be the research topic."
        ),
        "get_company_news": (
            "Get the latest news and developments for the company. "
            "Returns recent headlines, news summaries, and source links."
        ),
        "analyze_competitors": (
            "Research and analyze the company's competitors and market positioning. "
            "Returns competitive landscape analysis and market share information."
        ),
        "get_industry_trends": (
            "Research industry trends, outlook, and forecasts relevant to the company. "
            "Returns analysis of market trends and industry developments."
        ),
    }

    # Only these two read the query; keying the rest on it would let each
    # rewording of the same request miss the cache and be charged again.
    query_tools = {"web_search", "deep_research"}

    # Query tools take a free-text ``query``; the rest take nothing, and any
    # named argument a model supplies (ticker, days, max_results) is ignored.
    if search_budget:
        return [
            _research_tool(
                name,
                descriptions[name],
                query_tool=name in query_tools,
                run=lambda query, name=name, func=func: _metered_search(
                    ticker, name, query if name in query_tools else "", func, search_budget
                ),
            )
            for name, func in searches.items()
        ]

    return [
        _research_tool(
            name,
            descriptions[name],
            query_tool=name in query_tools,
            run=lambda query, func=func: func(query, None),
        )
        for name, func in searches.items()
    ]


def _research_tool(
    name: str,
    description: str,
    query_tool: bool,
    run: Callable[[str], Awaitable[str]],
) -> StructuredTool:
    """Wrap an async search as a coroutine-only StructuredTool."""
    if query_tool:
        return StructuredTool.from_function(
            name=name,
            description=description,
            func=None,
            coroutine=lambda query="": run(query),
            args_schema=QueryArgs,
        )
    return StructuredTool.from_function(
        name=name,
        description=description,
        func=None,
        coroutine=lambda: run(""),
        args_schema=NoArgs,
    )


def clear_research_cache() -> None:
    """Clear all cached research results."""
    _research_cache.clear()
