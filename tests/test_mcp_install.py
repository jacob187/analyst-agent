"""``uvx --from <repo> analyst-mcp`` works from outside the repo: uv builds
the project, resolves its dependencies (network) and the server completes an
MCP handshake and lists its tools.

``--no-cache`` builds the checkout as it is now. Without it uvx reuses the
environment it cached on an earlier run (``--refresh`` and
``--refresh-package`` too), so it would test a stale build of this repo."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

from agents.mcp_server.server import build_server

REPO = Path(__file__).resolve().parent.parent
PROVIDER_KEYS = ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")

pytestmark = pytest.mark.network


async def test_uvx_from_the_repo_path_serves_the_tools(tmp_path):
    uvx = shutil.which("uvx")
    if uvx is None:
        pytest.skip("uvx is not installed")
    env = {k: v for k, v in os.environ.items() if k not in PROVIDER_KEYS and k != "SEC_HEADER"}
    env["DB_PATH"] = str(tmp_path / "absent.db")
    # uvx's scratch tool dir: keep the user's ~/.local/share/uv/tools untouched.
    env["UV_TOOL_DIR"] = str(tmp_path / "uv-tools")
    params = StdioServerParameters(
        command=uvx, args=["--no-cache", "--from", str(REPO), "analyst-mcp"], env=env, cwd=str(tmp_path),
    )

    # Without a cache uvx downloads every dependency before the server starts.
    with anyio.fail_after(600):
        async with Client(params) as client:
            server_name = client.server_info.name
            installed = {tool.name: tool.description for tool in (await client.list_tools()).tools}
    async with Client(build_server()) as client:
        checkout = {tool.name: tool.description for tool in (await client.list_tools()).tools}

    assert server_name == "analyst-agent"
    assert {"get_filing_section", "verify_figures", "get_cached_analysis", "get_market_overview"} <= set(installed)
    assert len(installed) == 10
    # The build is this checkout's: same tools, same descriptions.
    assert installed == checkout
