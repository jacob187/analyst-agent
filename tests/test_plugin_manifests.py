"""The analyst-agent plugin installs from this repo in Claude Code and Codex.

Checks the real files: both plugin manifests, the shared ``plugin/.mcp.json``,
both repo-root marketplace catalogs, and the README install section.

Schemas pinned from these pages (read 2026-12-06):

- Claude Code plugin manifest:
  https://code.claude.com/docs/en/plugins/manifest-reference
- Claude Code marketplace catalog:
  https://code.claude.com/docs/en/plugins/marketplace-reference
- Claude Code ``.mcp.json`` (``${VAR}`` expansion; stdio servers inherit
  Claude Code's own environment): https://code.claude.com/docs/en/mcp and
  https://code.claude.com/docs/en/debug-your-config
- Codex plugin packaging, ``.codex-plugin/plugin.json`` and the repo
  marketplace at ``.agents/plugins/marketplace.json``:
  https://developers.openai.com/codex/plugins/build (same page as
  https://developers.openai.com/plugins/build/plugins)
- Codex manifest fields (identity, ``skills``, ``mcpServers``, ``interface``):
  https://developers.openai.com/plugins/deploy/submission#manifest-fields
- Codex MCP server keys (``env`` is literal, ``env_vars`` forwards variables
  from Codex's environment): https://developers.openai.com/codex/mcp
- Codex manifest path rules (``./`` prefix, no ``..``; a bad path is ignored
  with only a log warning, so this test is the guard):
  https://github.com/openai/codex/blob/main/codex-rs/core-plugins/src/manifest.rs

Codex does not expand ``${VAR}`` in a plugin's ``.mcp.json`` and starts stdio
servers with only a small default environment, so the shared file forwards
``SEC_HEADER`` with ``env_vars``. Claude Code ignores that key and passes its
own environment to the server.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PLUGIN = REPO / "plugin"
REPO_URL = "https://github.com/jacob187/analyst-agent"
README_HEADING = "## Use from Claude Code / Codex / any MCP client"

# Fields of the Codex compatibility manifest, from the submission page's
# "Manifest fields" tables plus the `apps`/`hooks` keys the build page lists.
CODEX_MANIFEST_FIELDS = {
    "name", "version", "description", "author", "homepage", "repository", "license",
    "keywords", "extensions", "skills", "mcpServers", "interface", "id", "apps", "hooks",
}
CODEX_REQUIRED_FIELDS = {"name", "version", "description", "author", "interface"}
CODEX_AUTHOR_FIELDS = {"name", "email", "url"}
CODEX_INTERFACE_FIELDS = {
    "displayName", "shortDescription", "longDescription", "developerName", "category",
    "capabilities", "websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL",
    "defaultPrompt", "brandColor", "brandColorDark", "composerIcon", "composerIconDark",
    "logo", "logoDark",
}
CODEX_INTERFACE_REQUIRED = {
    "displayName", "shortDescription", "longDescription", "developerName", "category",
    "capabilities",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def codex_manifest() -> dict:
    return load(PLUGIN / ".codex-plugin" / "plugin.json")


@pytest.fixture(scope="module")
def claude_manifest() -> dict:
    return load(PLUGIN / ".claude-plugin" / "plugin.json")


@pytest.fixture(scope="module")
def mcp_config() -> dict:
    return load(PLUGIN / ".mcp.json")


def resolve_inside_plugin(path: str) -> Path:
    """A manifest path as Codex accepts it: ``./``-prefixed, no ``..``, inside the plugin."""
    assert isinstance(path, str), path
    assert path.startswith("./"), f"{path!r} must start with ./"
    assert ".." not in Path(path).parts and ".." not in path.split("/"), f"{path!r} has '..'"
    resolved = (PLUGIN / path).resolve()
    assert resolved.is_relative_to(PLUGIN.resolve()), f"{path!r} leaves plugin/"
    return resolved


def test_codex_manifest_paths_start_with_dot_slash_and_stay_inside_the_plugin(codex_manifest):
    resolve_inside_plugin(codex_manifest["skills"])
    mcp_path = resolve_inside_plugin(codex_manifest["mcpServers"])
    assert mcp_path == (PLUGIN / ".mcp.json").resolve()
    assert mcp_path.is_file()


def test_codex_manifest_uses_only_documented_fields(codex_manifest):
    assert set(codex_manifest) <= CODEX_MANIFEST_FIELDS, set(codex_manifest) - CODEX_MANIFEST_FIELDS
    assert CODEX_REQUIRED_FIELDS <= set(codex_manifest)
    assert set(codex_manifest["author"]) <= CODEX_AUTHOR_FIELDS
    assert codex_manifest["author"]["name"]

    interface = codex_manifest["interface"]
    assert set(interface) <= CODEX_INTERFACE_FIELDS, set(interface) - CODEX_INTERFACE_FIELDS
    assert CODEX_INTERFACE_REQUIRED <= set(interface)
    # Submission limits from the listing-metadata table.
    assert len(interface["displayName"]) <= 30
    assert len(interface["shortDescription"]) <= 30
    assert len(interface.get("defaultPrompt", [])) <= 3
    assert all(len(prompt) <= 128 for prompt in interface.get("defaultPrompt", []))


def test_both_manifests_name_the_same_plugin_skills_and_mcp_config(codex_manifest, claude_manifest):
    for key in ("name", "version", "skills", "mcpServers"):
        assert codex_manifest[key] == claude_manifest[key], key
    assert codex_manifest["name"] == "analyst-agent"


def release_tag(manifest) -> str:
    """The git tag a plugin release installs its server from: ``v`` + the plugin version."""
    return f"v{manifest['version']}"


def test_plugin_version_is_the_package_version(claude_manifest):
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert claude_manifest["version"] == project["version"]


def test_mcp_config_starts_the_server_from_the_release_tag_with_sec_header_from_the_environment(
    mcp_config, claude_manifest
):
    servers = mcp_config["mcpServers"]
    assert list(servers) == ["analyst-agent"]
    server = servers["analyst-agent"]
    assert server["command"] == "uvx"
    # Pinned to the release tag, never the default branch: the skills are
    # checked against the server in this checkout, and uvx ignores uv.lock.
    assert server["args"] == ["--from", f"git+{REPO_URL}@{release_tag(claude_manifest)}", "analyst-mcp"]

    scripts = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["scripts"]
    assert server["args"][-1] in scripts

    # Forwarded by name, never written as a value: an `env` entry would be
    # literal in Codex and would override the forwarded one.
    assert "SEC_HEADER" in server["env_vars"]
    assert "SEC_HEADER" not in server.get("env", {})


def test_claude_marketplace_lists_the_plugin_from_the_plugin_dir(claude_manifest):
    catalog = load(REPO / ".claude-plugin" / "marketplace.json")
    assert catalog["owner"]["name"]
    entries = {entry["name"]: entry for entry in catalog["plugins"]}
    assert entries[claude_manifest["name"]]["source"] == "./plugin"


def test_codex_marketplace_lists_the_plugin_from_the_plugin_dir(codex_manifest):
    catalog = load(REPO / ".agents" / "plugins" / "marketplace.json")
    entries = {entry["name"]: entry for entry in catalog["plugins"]}
    entry = entries[codex_manifest["name"]]
    assert entry["source"] == {"source": "local", "path": "./plugin"}
    # The build page says to always include these on each entry.
    assert {"installation", "authentication"} <= set(entry["policy"])
    assert entry["category"]


@pytest.fixture(scope="module")
def readme_section() -> str:
    readme = (REPO / "README.md").read_text()
    assert README_HEADING in readme
    section = readme.split(README_HEADING, 1)[1]
    return re.split(r"^## ", section, maxsplit=1, flags=re.MULTILINE)[0]


def test_readme_install_section_names_commands_and_files_that_exist(readme_section, claude_manifest):
    assert "SEC_HEADER" in readme_section

    scripts = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["scripts"]
    for script in re.findall(r"uvx --from \S+ ([\w-]+)", readme_section):
        assert script in scripts, script
    for script in re.findall(r"uv run ([\w-]+)", readme_section):
        assert script in scripts, script

    for link in re.findall(r"\]\((?!https?://|#)([^)]+)\)", readme_section):
        assert (REPO / link).exists(), link

    claude_catalog = load(REPO / ".claude-plugin" / "marketplace.json")
    installs = re.findall(r"claude plugin install ([\w.-]+)@([\w.-]+)", readme_section)
    assert installs == [(claude_manifest["name"], claude_catalog["name"])]

    repo_slug = REPO_URL.removeprefix("https://github.com/")
    for client in ("claude", "codex"):
        added = re.findall(rf"{client} plugin marketplace add (\S+)", readme_section)
        assert added == [repo_slug], client
    tagged = f"git+{REPO_URL}@{release_tag(claude_manifest)}"
    assert tagged in readme_section
    # Every uvx install from git in the section names the release tag.
    assert re.findall(r"git\+\S*analyst-agent(?!@)\b", readme_section) == []
