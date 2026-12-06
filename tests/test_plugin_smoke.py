"""Headless smoke test of the plugin in a real Claude Code session.

``claude -p --plugin-dir <copy of plugin/>`` answers a figure question about a
fixed ticker; the stream-json transcript must show a ``verify_figures`` call
on the plugin's MCP server, and the answer must cite an accession number.

The committed ``plugin/.mcp.json`` starts the server from GitHub's default
branch, which isn't this checkout. So the test copies ``plugin/`` into a temp
dir and points the copy's server at this checkout with
``uv run --project <repo> analyst-mcp`` (same server name and ``env_vars``).
``uvx --from <repo>`` would keep serving its cached build after edits, even
with ``--refresh``; ``uv run`` uses the checkout's editable install.

The smoke test is marked ``network`` (deselected by default): it runs the
user's Claude subscription, SEC EDGAR and the ``analyst-mcp`` server, so run it
by hand:

    uv run pytest tests/test_plugin_smoke.py -m network -s

Skips when ``SEC_HEADER`` is unset, the ``claude`` CLI isn't on PATH or the
plugin manifests don't exist. The other tests here are pure and run by default.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLUGIN = REPO / "plugin"
MANIFEST = Path(".claude-plugin") / "plugin.json"
MCP_CONFIG = Path(".mcp.json")
TICKER = "AAPL"
QUESTION = (
    f"What were {TICKER}'s total net sales and net income in its latest fiscal year, "
    "according to its latest 10-K? Cite the filing."
)
# Dashed (0000320193-24-000123) or undashed (000032019324000123); the undashed
# form also matches the accession folder of an EDGAR archive URL
# (.../Archives/edgar/data/320193/000032019324000123/...).
ACCESSION_RE = re.compile(r"\b(?:\d{10}-\d{2}-\d{6}|\d{18})\b")
TIMEOUT_SECONDS = 600


def _only_server(config: dict) -> tuple[str, dict]:
    servers = config.get("mcpServers", config)
    assert len(servers) == 1, f"expected one MCP server, found {list(servers)}"
    return next(iter(servers.items()))


def _local_server_config(config: dict, repo: Path) -> dict:
    """``config`` with its one server run from the checkout at ``repo``: same
    server name, script and other keys (``env_vars``), new command."""
    name, server = _only_server(config)
    script = server["args"][-1]
    return {"mcpServers": {name: {**server, "command": "uv", "args": ["run", "--project", str(repo), script]}}}


def _local_plugin(dest: Path) -> Path:
    """Copy ``plugin/`` to ``dest`` and point the copy's MCP server at this
    checkout. The committed ``plugin/.mcp.json`` is never written."""
    copy = dest / "plugin"
    shutil.copytree(PLUGIN, copy)
    config_path = copy / MCP_CONFIG
    config_path.write_text(json.dumps(_local_server_config(json.loads(config_path.read_text()), REPO), indent=2))
    return copy


def _tool_prefix(plugin_dir: Path) -> str:
    """``mcp__plugin_<plugin>_<server>__``: how Claude Code names the plugin's
    MCP tools (characters outside [A-Za-z0-9_-] become '_')."""
    plugin = json.loads((plugin_dir / MANIFEST).read_text())["name"]
    server, _ = _only_server(json.loads((plugin_dir / MCP_CONFIG).read_text()))

    def clean(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_-]", "_", s)

    return f"mcp__plugin_{clean(plugin)}_{clean(server)}__"


def _events(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            events.append(json.loads(line))
    return events


def _blocks(events: list[dict], role: str, kind: str) -> list[dict]:
    return [
        block
        for event in events
        if event.get("type") == role
        for block in (event.get("message") or {}).get("content") or []
        if isinstance(block, dict) and block.get("type") == kind
    ]


@pytest.mark.network
def test_figure_question_runs_verify_figures_and_cites_an_accession(tmp_path):
    if not (os.environ.get("SEC_HEADER") or "").strip():
        pytest.skip("SEC_HEADER is not set; the MCP server's SEC tools need it")
    if shutil.which("claude") is None:
        pytest.skip("the claude CLI is not on PATH")
    if not ((PLUGIN / MANIFEST).is_file() and (PLUGIN / MCP_CONFIG).is_file()):
        pytest.skip(f"plugin manifests not present ({PLUGIN / MANIFEST}, {PLUGIN / MCP_CONFIG})")

    plugin_dir = _local_plugin(tmp_path)
    prefix = _tool_prefix(plugin_dir)
    workdir = tmp_path / "work"
    workdir.mkdir()
    proc = subprocess.run(
        [
            "claude", "-p", QUESTION,
            "--plugin-dir", str(plugin_dir),
            "--output-format", "stream-json", "--verbose",
            "--permission-mode", "dontAsk",
            "--allowedTools", "Skill", f"{prefix}*",
        ],
        cwd=workdir,  # no project CLAUDE.md, settings or skills from this repo
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
    )
    events = _events(proc.stdout)
    tool_uses = _blocks(events, "assistant", "tool_use")
    called = [use["name"] for use in tool_uses]
    errors = [str(r.get("content"))[:300] for r in _blocks(events, "user", "tool_result") if r.get("is_error")]
    context = f"exit {proc.returncode}; tools called: {called}; tool errors: {errors}; stderr: {proc.stderr[-1000:]}"

    results = [event for event in events if event.get("type") == "result"]
    assert results, f"no result event in the transcript; {context}"
    result = results[-1]
    assert not result.get("is_error"), f"the run ended in an error: {result}; {context}"

    verify_calls = [use for use in tool_uses if use["name"] == f"{prefix}verify_figures"]
    assert verify_calls, f"verify_figures was never called; {context}"
    assert any(str(use["input"].get("ticker", "")).upper() == TICKER for use in verify_calls), context

    answer = result.get("result") or ""
    assert ACCESSION_RE.search(answer), f"the answer cites no accession number:\n{answer}\n{context}"


@pytest.mark.parametrize("text", [
    "Source: 10-K filed 2024-11-01, accession 0000320193-24-000123.",
    "Source: 10-K filed 2024-11-01, accession 000032019324000123.",
    "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm",
])
def test_accession_pattern_accepts_dashed_undashed_and_archive_url_forms(text):
    assert ACCESSION_RE.search(text)


@pytest.mark.parametrize("text", [
    "CIK 0000320193, fiscal 2024, net sales of $391,035 million.",
    "accession 0000320193-24-00012",
    "0000320193240001234",
])
def test_accession_pattern_rejects_other_numbers(text):
    assert not ACCESSION_RE.search(text)


def test_local_server_config_runs_this_checkout_with_the_same_server_and_env():
    committed = {
        "mcpServers": {
            "analyst-agent": {
                "command": "uvx",
                "args": ["--from", "git+https://github.com/jacob187/analyst-agent@v0.2.0", "analyst-mcp"],
                "env_vars": ["SEC_HEADER", "DB_PATH"],
            }
        }
    }
    repo = Path("/checkout/analyst-agent")

    local = _local_server_config(committed, repo)

    assert local == {
        "mcpServers": {
            "analyst-agent": {
                "command": "uv",
                "args": ["run", "--project", str(repo), "analyst-mcp"],
                "env_vars": ["SEC_HEADER", "DB_PATH"],
            }
        }
    }
    assert committed["mcpServers"]["analyst-agent"]["args"][1].startswith("git+"), "input left unchanged"


def test_local_server_config_refuses_a_config_with_more_than_one_server():
    two = {"mcpServers": {"a": {"command": "uvx", "args": ["x"]}, "b": {"command": "uvx", "args": ["y"]}}}
    with pytest.raises(AssertionError, match="one MCP server"):
        _local_server_config(two, Path("/checkout"))
