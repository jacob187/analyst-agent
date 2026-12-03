"""Text the stock tools hand the LLM must be internally consistent.

Regressions seen in a live NVDA answer: the dividend yield was printed as 61%
(yfinance already reports percent; the tool multiplied by 100 again), and an
unlabeled "Period change" over the whole fetched month sat under a list of only
the last 10 days, so the model judged the data contradictory.
"""

import pandas as pd
import pytest

from agents.technical_workflow import indicator_window
from agents.tools.stock_tools import _tool_stock_info, _tool_stock_price_history

_DATES = pd.bdate_range("2026-10-27", "2026-11-24")
_CLOSES = [180.0 + i for i in range(len(_DATES) - 1)] + [155.38]


class _FakeYfTicker:
    """yf.Ticker at the external-API boundary, shaped like yfinance 1.x output."""

    def __init__(self, symbol: str):
        self.info = {
            "regularMarketPrice": 155.38,
            "regularMarketPreviousClose": 165.05,
            "dividendYield": 0.61,  # percent, as yfinance 1.x reports it
            "trailingPE": 17.7,
        }
        self.fast_info: dict = {}

    def history(self, period="1mo", interval="1d"):
        return pd.DataFrame(
            {"Open": _CLOSES, "High": _CLOSES, "Low": _CLOSES, "Close": _CLOSES, "Volume": 1_000_000},
            index=_DATES,
        )


@pytest.fixture(autouse=True)
def fake_yfinance(monkeypatch):
    monkeypatch.setattr("yfinance.Ticker", _FakeYfTicker)
    indicator_window._retriever_cache.clear()
    yield
    indicator_window._retriever_cache.clear()


def test_dividend_yield_is_not_scaled_twice():
    out = _tool_stock_info("NVDA")
    assert "Dividend Yield: 0.61%" in out
    assert "61.00%" not in out


def test_price_history_labels_each_change_window():
    out = _tool_stock_price_history("NVDA", period="1mo")

    listed = [line for line in out.splitlines() if line.startswith("20")]
    assert len(listed) == 10
    first_listed_close = float(listed[0].split("Close $")[1].split(",")[0])

    assert "Period change:" not in out
    ten_day = next(line for line in out.splitlines() if line.startswith("Change over the 10 days listed"))
    assert f"close ${first_listed_close:.2f}" in ten_day
    assert "close $155.38" in ten_day
    full = next(line for line in out.splitlines() if line.startswith("Change over the full 1mo period"))
    assert "2026-10-27 close $180.00" in full
