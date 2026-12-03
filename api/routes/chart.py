"""Chart data endpoint — serves OHLCV candles + indicator time series.

Performance notes:
- Server-side TTL cache avoids repeated yfinance network calls (200-800ms each).
  The cache stores the full payload (candles + ALL indicators); per-request
  indicator filtering is a cheap dict comprehension after the cache lookup.
- Candle formatting uses vectorized pandas ops instead of row-by-row iloc.
- Batch quotes endpoint fetches live quotes concurrently via the shared
  `fetch_live_quote` — used by the watchlist page instead of N chart fetches.
"""

import asyncio
import re
import weakref
from enum import Enum
from typing import Optional

import pandas as pd
from cachetools import TTLCache
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from agents.technical_workflow.get_stock_data import fetch_live_quote

router = APIRouter()


class ChartPeriod(str, Enum):
    one_week = "1w"
    one_month = "1mo"
    three_months = "3mo"
    six_months = "6mo"
    one_year = "1y"


# Bar interval per user-facing display period. The fetch period (with
# MA200 pre-roll) is resolved inside `fetch_indicator_window`.
_INTERVAL_FOR_PERIOD: dict[str, str] = {
    "1w":  "15m",
    "1mo": "1h",
    "3mo": "1h",
    "6mo": "1d",
    "1y":  "1d",
}

# Map UI period values to the indicator-window display_period vocabulary.
# "1w" → "5d" because yfinance uses "5d" for a week of trading data.
_DISPLAY_PERIOD: dict[str, str] = {
    "1w":  "5d",
    "1mo": "1mo",
    "3mo": "3mo",
    "6mo": "6mo",
    "1y":  "1y",
}

# All available chart indicators
_ALL_INDICATORS = {"ma5", "ma10", "ma20", "ma50", "ma200", "rsi", "macd", "bollinger"}

# Server-side cache: (ticker, period) -> full_payload.
# Stores candles + all indicators so different indicator requests share one fetch.
# Bounded by cachetools to prevent unbounded growth under ticker rotation.
_chart_cache: TTLCache = TTLCache(maxsize=256, ttl=60)


def _fetch_chart_payload(ticker: str, period_value: str) -> Optional[dict]:
    """Fetch + compute the full chart payload synchronously.

    Delegates indicator-aware fetching (MA200 pre-roll, display trimming) to
    `agents.technical_workflow.indicator_window`. Returns None when no historical
    data is available so the caller can raise HTTP 404 cleanly.
    """
    from agents.technical_workflow.indicator_window import fetch_indicator_window
    from agents.technical_workflow.process_technical_indicators import TechnicalIndicators

    interval = _INTERVAL_FOR_PERIOD[period_value]
    display_period = _DISPLAY_PERIOD[period_value]

    window = fetch_indicator_window(ticker, display_period, interval)
    if window is None:
        return None

    intraday = interval != "1d"

    # Compute indicators on the full pre-roll window, but format only the
    # display window in the output series.
    ti = TechnicalIndicators(ticker)
    all_indicators = ti.calculate_chart_indicators(
        window.full, intraday=intraday, display_index=window.display.index,
    )

    candles = _format_candles(window.display, intraday=intraday)

    patterns: list[dict] = []
    try:
        from agents.technical_workflow.pattern_recognition import PatternRecognitionEngine
        engine = PatternRecognitionEngine()
        raw_patterns = engine.detect_all_patterns(window.display)
        for p in raw_patterns:
            pattern_entry: dict = {
                "type": p.get("type", ""),
                "direction": p.get("direction", ""),
                "confidence": round(p.get("confidence", 0), 2),
            }
            if "days_ago" in p and candles:
                idx = max(0, len(candles) - 1 - p["days_ago"])
                pattern_entry["time"] = candles[idx]["time"]
            patterns.append(pattern_entry)
    except Exception:
        pass  # Patterns are supplementary

    from agents.technical_workflow.indicator_window import get_retriever
    quote = get_retriever(ticker).get_live_price()

    return {
        "candles": candles,
        "all_indicators": all_indicators,
        "quote": quote,
        "patterns": patterns,
    }


def _format_candles(df: pd.DataFrame, intraday: bool = False) -> list[dict]:
    """Vectorized OHLCV formatting.

    For daily data, uses "YYYY-MM-DD" strings (Lightweight Charts date format).
    For intraday data, uses Unix timestamps (Lightweight Charts UTCTimestamp).

    Drops rows with NaN in any OHLC column — those candles are unrenderable
    and would also break JSON serialization (NaN is not valid JSON).
    """
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    if intraday:
        # Convert timezone-aware datetimes to UTC unix timestamps
        times = (df.index.astype("int64") // 10**9).tolist()
    else:
        times = df.index.strftime("%Y-%m-%d").tolist()

    candle_df = pd.DataFrame({
        "time": times,
        "open": df["Open"].round(2),
        "high": df["High"].round(2),
        "low": df["Low"].round(2),
        "close": df["Close"].round(2),
        "volume": df["Volume"].fillna(0).astype(int),
    })
    return candle_df.to_dict("records")


@router.get("/stock/{ticker}/chart")
async def get_chart_data(
    ticker: str,
    period: ChartPeriod = ChartPeriod.one_year,
    indicators: Optional[str] = Query(
        default="ma20,ma50,ma200,rsi,macd,bollinger",
        description="Comma-separated indicator names",
        max_length=200,
    ),
):
    """Return OHLCV candles and indicator time series for chart rendering."""
    if not re.match(r"^[A-Za-z0-9.\-]{1,10}$", ticker):
        raise HTTPException(status_code=422, detail="Invalid ticker symbol")

    ticker = ticker.upper()

    # Parse requested indicators. The Query() max_length is the boundary
    # guard; the slice here defends against any future caller that bypasses
    # FastAPI validation.
    if indicators:
        requested = set(indicators.split(",")[:20])
    else:
        requested = _ALL_INDICATORS
    invalid = requested - _ALL_INDICATORS
    if invalid:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown indicators: {', '.join(invalid)}. Valid: {', '.join(sorted(_ALL_INDICATORS))}",
        )

    # Check server-side cache (keyed on ticker + period, not indicators —
    # we cache the full payload and filter afterward)
    cache_key = (ticker, period.value)
    full_data = _chart_cache.get(cache_key)
    if full_data is None:
        # Offload the entire blocking pipeline (yfinance fetch, indicators,
        # pattern detection, live quote) so the event loop stays responsive
        # during the ~500–800ms call.
        full_data = await asyncio.to_thread(_fetch_chart_payload, ticker, period.value)
        if full_data is None:
            raise HTTPException(status_code=404, detail=f"No data found for {ticker}")
        _chart_cache[cache_key] = full_data

    # Filter to only requested indicators (cheap dict comprehension)
    filtered_indicators = {
        k: v for k, v in full_data["all_indicators"].items() if k in requested
    }

    return JSONResponse(
        content={
            "candles": full_data["candles"],
            "indicators": filtered_indicators,
            "quote": full_data.get("quote", {}),
            "patterns": full_data.get("patterns", []),
        },
        headers={"Cache-Control": "public, max-age=60"},
    )


# =============================================================================
# Batch quotes — lightweight endpoint for watchlist price display.
#
# Fetches each ticker's quote concurrently via the shared `fetch_live_quote`
# (the same helper behind the company profile), so watchlist prices always
# match the company page. This replaces N individual /stock/{t}/chart calls
# that each pulled a full year of OHLCV + indicators + patterns just to read
# a single price number.
# =============================================================================

_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-]{1,10}$")

# Per-ticker quote cache: ticker -> quote dict. Per ticker (not per request set)
# so requests with different ticker sets share fresh quotes and can't bypass it.
# Only non-empty quotes are stored, so a failed ticker is retried on the next poll.
_quotes_cache: TTLCache = TTLCache(maxsize=256, ttl=30)

# Concurrent Yahoo quote fetches across all batch requests. The limit is applied
# on the event loop before `to_thread`, so waiting requests hold no threads. An
# asyncio.Semaphore belongs to one loop, so it is created lazily per running loop
# (the app and the tests use more than one).
_QUOTE_FETCH_CONCURRENCY = 4
_quote_fetch_slots: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _quote_slots() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    slots = _quote_fetch_slots.get(loop)
    if slots is None:
        slots = _quote_fetch_slots[loop] = asyncio.Semaphore(_QUOTE_FETCH_CONCURRENCY)
    return slots


async def _quote_for(ticker: str) -> dict:
    """Cached quote for one ticker, fetched in a worker thread at most
    `_QUOTE_FETCH_CONCURRENCY` at a time."""
    async with _quote_slots():
        # A request queued behind the limit may find the quote already fetched.
        cached = _quotes_cache.get(ticker)
        if cached is not None:
            return cached
        quote = await asyncio.to_thread(fetch_live_quote, ticker)
        if quote:
            _quotes_cache[ticker] = quote
        return quote


@router.post("/stock/quotes")
async def get_batch_quotes(data: dict):
    """Return live price quotes for multiple tickers in a single request.

    Body: {"tickers": ["AAPL", "MSFT", "GOOGL"]}

    Each quote comes from `fetch_live_quote` (Yahoo's quote endpoint), the
    same source as the company profile quote.
    """
    tickers_raw = data.get("tickers", [])
    if not isinstance(tickers_raw, list) or len(tickers_raw) == 0:
        raise HTTPException(status_code=422, detail="tickers must be a non-empty list")
    if len(tickers_raw) > 10:
        raise HTTPException(status_code=422, detail="Maximum 10 tickers per request")

    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_raw if isinstance(t, str)))
    for t in tickers:
        if not _TICKER_RE.match(t):
            raise HTTPException(status_code=422, detail=f"Invalid ticker: {t}")

    # Same quote source as the company profile / chart header, fetched
    # concurrently (<= 10 tickers). Daily bars are NOT used: Yahoo emits a NaN
    # placeholder bar for the current session, and after dropping it the
    # "latest" close is the previous session's.
    # Each fetch is several Yahoo requests, so the fan-out is capped.
    results = await asyncio.gather(*(_quote_for(t) for t in tickers))
    quotes: dict[str, dict] = {
        t: quote for t, quote in zip(tickers, results) if quote
    }

    # A ticker that failed (e.g. Yahoo throttling) isn't cached, so it is
    # retried on the next poll; the browser must not cache the partial reply.
    if len(quotes) < len(tickers):
        return JSONResponse(content={"quotes": quotes}, headers={"Cache-Control": "no-store"})

    return JSONResponse(
        content={"quotes": quotes},
        headers={"Cache-Control": "public, max-age=30"},
    )
