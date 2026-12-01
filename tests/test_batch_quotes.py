"""Watchlist batch quotes must agree with the company-profile quote.

Regression: the batch endpoint derived price/change from daily bars via
``yf.download``. Yahoo emits a placeholder bar for the current session with
NaN OHLC; dropping it left the *previous* session's close as the "latest"
price (NVDA showed Nov 23's $165.05 while the profile showed Nov 24's $155.38).
Both paths now go through ``fetch_live_quote``.
"""

import sys
import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agents.technical_workflow.get_stock_data import (
    YahooFinanceDataRetrieval,
    fetch_live_quote,
)
from api.main import app
from api.routes import chart

# Quote-endpoint values for the Nov 24 session (what the profile page shows).
_INFO = {
    "NVDA": {"regularMarketPrice": 155.38, "regularMarketPreviousClose": 165.05},
    "MSFT": {"regularMarketPrice": 496.13, "regularMarketPreviousClose": 492.50},
}


class _FakeYfTicker:
    """Stands in for yf.Ticker at the external-API boundary."""

    def __init__(self, symbol: str):
        self.info = dict(_INFO[symbol]) if symbol in _INFO else {}
        self.fast_info: dict = {}


def _stale_download(tickers, **_kwargs) -> pd.DataFrame:
    """yf.download shape (MultiIndex Price x Ticker) as returned after the
    Nov 24 close: the current session's row is an all-NaN placeholder."""
    index = pd.to_datetime(["2026-11-20", "2026-11-21", "2026-11-23", "2026-11-24"])
    closes = {
        "NVDA": [125.50, 125.50, 165.05, np.nan],
        "MSFT": [489.00, 484.50, 492.50, np.nan],
    }
    cols = pd.MultiIndex.from_product([["Close"], tickers], names=["Price", "Ticker"])
    return pd.DataFrame({("Close", t): closes[t] for t in tickers}, index=index, columns=cols)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("yfinance.Ticker", _FakeYfTicker)
    # If anything still derives quotes from daily bars it gets the stale frame.
    monkeypatch.setattr("yfinance.download", _stale_download, raising=False)
    chart._quotes_cache.clear()
    yield TestClient(app)
    chart._quotes_cache.clear()


def test_batch_quote_is_current_session_not_previous_close(client):
    resp = client.post("/stock/quotes", json={"tickers": ["NVDA"]})

    assert resp.status_code == 200
    q = resp.json()["quotes"]["NVDA"]
    assert q["price"] == 155.38
    assert q["previousClose"] == 165.05
    assert q["changePercent"] == -5.86


def test_batch_quotes_match_profile_quote(client):
    resp = client.post("/stock/quotes", json={"tickers": ["NVDA", "MSFT"]})

    quotes = resp.json()["quotes"]
    for ticker in ("NVDA", "MSFT"):
        profile_quote = YahooFinanceDataRetrieval(ticker).get_live_price()
        assert quotes[ticker] == profile_quote
    assert quotes["MSFT"]["price"] == 496.13
    assert quotes["MSFT"]["changePercent"] == 0.74


def test_unknown_ticker_is_omitted_not_failed(client):
    resp = client.post("/stock/quotes", json={"tickers": ["NVDA", "ZZZZ"]})

    assert resp.status_code == 200
    assert set(resp.json()["quotes"]) == {"NVDA"}


def test_partial_result_is_not_cached(client, monkeypatch):
    """A ticker that fails (e.g. Yahoo throttling) is retried on the next poll
    rather than served blank from cache for the TTL."""
    first = client.post("/stock/quotes", json={"tickers": ["NVDA", "MSFT"]})
    assert first.status_code == 200
    assert set(first.json()["quotes"]) == {"NVDA", "MSFT"}
    assert "max-age=30" in first.headers["cache-control"]

    chart._quotes_cache.clear()
    monkeypatch.setitem(_INFO, "MSFT", {})  # MSFT now fails upstream
    partial = client.post("/stock/quotes", json={"tickers": ["NVDA", "MSFT"]})
    assert set(partial.json()["quotes"]) == {"NVDA"}
    assert partial.headers["cache-control"] == "no-store"

    monkeypatch.setitem(_INFO, "MSFT", {"regularMarketPrice": 496.13, "regularMarketPreviousClose": 492.50})
    recovered = client.post("/stock/quotes", json={"tickers": ["NVDA", "MSFT"]})
    assert set(recovered.json()["quotes"]) == {"NVDA", "MSFT"}


def test_duplicate_tickers_are_fetched_once(client):
    resp = client.post("/stock/quotes", json={"tickers": ["NVDA", "nvda", "NVDA"]})

    assert resp.status_code == 200
    assert set(resp.json()["quotes"]) == {"NVDA"}
    assert "max-age=30" in resp.headers["cache-control"]


def _busy_pool_threads() -> int:
    """Default-executor threads doing work right now. An idle worker waits for
    its next task inside ``ThreadPoolExecutor``'s ``_worker`` loop, so its
    innermost Python frame is ``_worker``; a worker running (or blocked inside)
    a task has deeper frames. Idle workers the pool kept around don't count."""
    frames = sys._current_frames()
    busy = 0
    for t in threading.enumerate():
        if not t.name.startswith("asyncio_"):
            continue
        frame = frames.get(t.ident)
        if frame is not None and frame.f_code.co_name != "_worker":
            busy += 1
    return busy


class _SlowYfTicker:
    """yf.Ticker whose quote fetch is slow and records how many run at once,
    and how many executor threads are busy meanwhile."""

    lock = threading.Lock()
    running = 0
    peak = 0
    peak_busy_threads = 0
    fetched: list[str] = []

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.fast_info: dict = {}

    @property
    def info(self) -> dict:
        cls = _SlowYfTicker
        with cls.lock:
            cls.running += 1
            cls.fetched.append(self.symbol)
            cls.peak = max(cls.peak, cls.running)
            cls.peak_busy_threads = max(cls.peak_busy_threads, _busy_pool_threads())
        time.sleep(0.05)
        with cls.lock:
            cls.running -= 1
        return {"regularMarketPrice": 10.0, "regularMarketPreviousClose": 9.0}


@pytest.fixture
def slow_client(monkeypatch):
    _SlowYfTicker.running = _SlowYfTicker.peak = _SlowYfTicker.peak_busy_threads = 0
    _SlowYfTicker.fetched = []
    monkeypatch.setattr("yfinance.Ticker", _SlowYfTicker)
    chart._quotes_cache.clear()
    yield TestClient(app)
    chart._quotes_cache.clear()


_TEN = [f"T{i}" for i in range(10)]


def test_fetch_concurrency_is_bounded_without_parking_threads(slow_client):
    """Waiting for a slot happens on the event loop: at most 4 fetches run,
    and no default-executor thread sits blocked behind them."""
    resp = slow_client.post("/stock/quotes", json={"tickers": _TEN})

    assert resp.status_code == 200
    assert set(resp.json()["quotes"]) == set(_TEN)
    assert 1 < _SlowYfTicker.peak <= 4
    # Busy, not total: the pool may keep idle workers from earlier work.
    assert _SlowYfTicker.peak_busy_threads <= 4


def test_overlapping_ticker_set_refetches_only_new_tickers(slow_client):
    slow_client.post("/stock/quotes", json={"tickers": ["T0", "T1", "T2"]})
    _SlowYfTicker.fetched.clear()

    resp = slow_client.post("/stock/quotes", json={"tickers": ["T1", "T2", "T3"]})

    assert set(resp.json()["quotes"]) == {"T1", "T2", "T3"}
    assert _SlowYfTicker.fetched == ["T3"]


def test_zero_previous_close_still_returns_price(monkeypatch):
    monkeypatch.setitem(_INFO, "NEWCO", {"regularMarketPrice": 10.5, "regularMarketPreviousClose": 0})
    monkeypatch.setattr("yfinance.Ticker", _FakeYfTicker)

    assert fetch_live_quote("NEWCO") == {"price": 10.5}


def test_fetch_live_quote_empty_on_failure(monkeypatch):
    monkeypatch.setattr("yfinance.Ticker", _FakeYfTicker)

    assert fetch_live_quote("ZZZZ") == {}
