"""``analyst-mcp``'s ``main()`` with yfinance faked at its boundary, for
tests/test_mcp_stdio.py. Run from the repo root: ``python -m tests.mcp_stdio_harness``.

Every index has prices except the Nasdaq, whose history request fails, so
``get_market_overview`` reaches ``YahooFinanceDataRetrieval``'s
"Error retrieving historical prices" ``print()`` to stdout, the stdio
server's protocol channel.
"""

from __future__ import annotations

import pandas as pd
import pytest

from agents.mcp_server import server

FAILING_SYMBOL = "^IXIC"
FAILURE = "Yahoo Finance returned 503"


class _Ticker:
    """yfinance ``Ticker``: five daily bars, or a failure for FAILING_SYMBOL."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.info: dict = {}
        self.fast_info: dict = {}

    def history(self, period: str = "1mo", interval: str = "1d", **_kwargs) -> pd.DataFrame:
        if self.symbol == FAILING_SYMBOL:
            raise ConnectionError(FAILURE)
        closes = [100.0, 101.0, 102.0, 103.0, 104.0]
        return pd.DataFrame(
            {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000},
            index=pd.bdate_range(end="2026-11-27", periods=len(closes)),
        )


def run() -> None:
    pytest.MonkeyPatch().setattr("yfinance.Ticker", _Ticker)
    server.main()


if __name__ == "__main__":
    run()
