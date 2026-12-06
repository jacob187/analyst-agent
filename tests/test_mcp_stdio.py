"""``analyst-mcp`` over real stdio: stdout carries only the MCP protocol.

The server runs as a subprocess (tests/mcp_stdio_harness.py) with yfinance
faked at its boundary: no network, no keys.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests.mcp_stdio_harness import FAILING_SYMBOL, FAILURE

REPO = Path(__file__).resolve().parent.parent
PROVIDER_KEYS = ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


async def test_a_print_during_a_tool_call_goes_to_stderr_not_the_protocol(tmp_path, caplog):
    env = {k: v for k, v in os.environ.items() if k not in PROVIDER_KEYS and k != "SEC_HEADER"}
    env["DB_PATH"] = str(tmp_path / "absent.db")
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tests.mcp_stdio_harness"], env=env, cwd=str(REPO),
    )
    stderr_path = tmp_path / "stderr.txt"

    with stderr_path.open("w") as stderr:
        async with Client(stdio_client(params, errlog=stderr)) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            first = await client.call_tool("get_market_overview", {})
            second = await client.call_tool("get_market_overview", {})

    assert "get_market_overview" in names
    for result in (first, second):
        assert not result.is_error, result.content
        text = result.content[0].text
        assert "S&P 500 (^GSPC):" in text and "Nasdaq: Data unavailable" in text
    # YahooFinanceDataRetrieval's print(), made while serving, is on stderr,
    # and nothing but JSON-RPC reached the client, even at the server's exit.
    assert f"Error retrieving historical prices for {FAILING_SYMBOL}: {FAILURE}" in stderr_path.read_text()
    assert "Failed to parse JSONRPC message" not in caplog.text
