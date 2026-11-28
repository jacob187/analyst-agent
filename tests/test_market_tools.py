"""Market tools are zero-argument: the tool function itself is the callable."""

import pandas as pd
import pytest

from agents.tools import market_tools

_TOOL_FUNCS = {
    "get_market_overview": market_tools._tool_market_overview,
    "get_macro_indicators": market_tools._tool_macro_indicators,
}


def _bars(closes: list[float]) -> pd.DataFrame:
    """yfinance-shaped OHLC bars ending at the given closes."""
    index = pd.date_range("2026-01-01", periods=len(closes), freq="D")
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000},
        index=index,
    )


class _FakeYfTicker:
    """yfinance's ``Ticker`` at the external-API boundary: a fixed history per symbol."""

    history_by_symbol = {
        "^GSPC": _bars([100.0, 110.0]),
        "^IXIC": _bars([200.0, 190.0]),
        "^DJI": _bars([300.0, 300.0]),
        "^VIX": _bars([20.0, 22.0]),
        "^TNX": _bars([4.0, 4.4]),
        "^FVX": _bars([3.0, 3.3]),
        "DX-Y.NYB": _bars([100.0, 99.0]),
    }

    def __init__(self, symbol: str):
        self.symbol = symbol

    def history(self, period: str = "1y", interval: str = "1d", **_kwargs) -> pd.DataFrame:
        return self.history_by_symbol[self.symbol]


@pytest.fixture
def yfinance_fixture(monkeypatch):
    monkeypatch.setattr("yfinance.Ticker", _FakeYfTicker)


@pytest.fixture
def tools():
    return {t.name: t for t in market_tools.create_market_tools()}


def test_tools_wrap_their_functions_directly(tools):
    assert set(tools) == set(_TOOL_FUNCS)
    for name, func in _TOOL_FUNCS.items():
        assert tools[name].func is func


def test_market_overview_runs_and_ignores_supplied_arguments(tools, yfinance_fixture):
    out = tools["get_market_overview"].invoke({"query": "ignored"})

    assert "S&P 500 (^GSPC):" in out
    assert "Level: 110.00" in out
    assert "Change: +10.00 (+10.00%)" in out
    assert "Change: -10.00 (-5.00%)" in out  # Nasdaq fell


def test_macro_indicators_run_and_ignore_supplied_arguments(tools, yfinance_fixture):
    out = tools["get_macro_indicators"].invoke({"query": "ignored"})

    assert "10-Year Treasury Yield:" in out
    assert "Current: 4.40%" in out  # yields carry a % unit
    assert "1-Month Change: +10.00%" in out
    assert "Current: 22.00\n" in out  # VIX has none
