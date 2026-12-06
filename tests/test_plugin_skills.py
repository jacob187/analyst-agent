"""The plugin's agent skills (``plugin/skills/<name>/SKILL.md``).

Each skill is a workflow a user's own Claude Code or Codex session follows
with the ``analyst-mcp`` server's tools. These tests read the files as text:
the frontmatter both clients accept, every tool a skill names against the
server's ``list_tools``, and the analysis rules ported from the hosted app's
prompts (verify figures, page through sections, cite form/date/accession).

Skill -> the prompts it was ported from (agents/prompts/, which stays the
app's source; the app never reads the skills):

- filing-review: sec_analysis.yaml (risk factors, MD&A, business,
  cybersecurity, legal, market risk, balance sheet, income, cash flow),
  agent.yaml SEC_AGENT_SYSTEM_PROMPT, graph.yaml SYNTHESIS_SYSTEM_PROMPT
- earnings-8k: sec_analysis.yaml EARNINGS_ANALYSIS_*, MATERIAL_EVENT_*,
  MDA_ANALYSIS_*; agent.yaml SEC_AGENT_SYSTEM_PROMPT; graph.yaml
  SYNTHESIS_SYSTEM_PROMPT
- technical-read: agent.yaml TECHNICAL_ANALYSIS_CONTEXT and
  SEC_AGENT_SYSTEM_PROMPT; briefing.yaml DAILY_BRIEFING_SYSTEM_PROMPT
- company-briefing: briefing.yaml DAILY_BRIEFING_*; agent.yaml
  TECHNICAL_ANALYSIS_CONTEXT, SEC_AGENT_SYSTEM_PROMPT; sec_analysis.yaml
  MDA/RISK/EARNINGS; graph.yaml SYNTHESIS_SYSTEM_PROMPT
- filing-changes: sec_analysis.yaml RISK_FACTORS_*, MDA_ANALYSIS_*;
  agent.yaml SEC_AGENT_SYSTEM_PROMPT; graph.yaml SYNTHESIS_SYSTEM_PROMPT
- verify-figures: quality_judge.yaml (mismatch vs unchecked);
  sec_analysis.yaml INCOME_STATEMENT_*, CASH_FLOW_*, BALANCE_SHEET_*;
  agent.yaml SEC_AGENT_SYSTEM_PROMPT
"""

from __future__ import annotations

import asyncio
import inspect
import re
from pathlib import Path

import pytest
import yaml
from mcp import Client

from agents.mcp_server import server as mcp_server
from agents.mcp_server.paging import PAGE_CHARS
from agents.mcp_server.server import build_server
from agents.sec_workflow.section_changes import SECTION_CHANGE_ITEMS, format_changes
from agents.technical_workflow.multi_timeframe import MultiTimeframeAnalyzer

SKILLS_DIR = Path(__file__).resolve().parent.parent / "plugin" / "skills"
SKILLS = ("filing-review", "earnings-8k", "technical-read", "company-briefing", "filing-changes", "verify-figures")
# Skills that read SEC filings (and so page through sections and cite them).
FILING_SKILLS = ("filing-review", "earnings-8k", "company-briefing", "filing-changes", "verify-figures")
# Skills whose answers can carry dollar figures from the statements.
FIGURE_SKILLS = SKILLS
MAX_DESCRIPTION = 1024
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

# Fields of the tools' results that skills name in backticks. Tool names and
# argument names/values come from the server's own list_tools.
RESULT_FIELDS = frozenset({
    "next_offset", "total_chars", "filing_date", "period_of_report",
    "date_of_report", "content_type", "has_earnings",
    "next_step", "analyzed_at",
    "checked_against", "filing_value", "fiscal_period",
})

_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_IDENT_RE = re.compile(r"^([a-z][a-z0-9_]*)(\()?")
_ARG_NAME_RE = re.compile(r"^\s*([a-z_][a-z0-9_]*)\s*(?:=|$)")


# ── Parsing ──────────────────────────────────────────────────────────────────


def _split(path: Path) -> tuple[dict, str]:
    text = path.read_text()
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    assert match, f"{path} has no '---' frontmatter block at the top"
    meta = yaml.safe_load(match.group(1))
    assert isinstance(meta, dict), f"{path} frontmatter is not a mapping"
    return meta, match.group(2)


def _body(name: str) -> str:
    return _split(SKILLS_DIR / name / "SKILL.md")[1]


def _paragraphs(body: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", body) if p.strip()]


def _mentions(body: str) -> list[tuple[str, bool, list[str]]]:
    """Each backticked identifier: (name, written as a call, argument names
    used in the call). ``get_filing_section(ticker, form, item, offset)`` ->
    ('get_filing_section', True, ['ticker', 'form', 'item', 'offset'])."""
    found = []
    for span in _CODE_SPAN_RE.findall(body):
        match = _IDENT_RE.match(span.strip())
        if not match:
            continue
        name, is_call = match.group(1), bool(match.group(2))
        args = []
        if is_call:
            inner = span.strip()[match.end():].rsplit(")", 1)[0]
            args = [m.group(1) for part in inner.split(",") if (m := _ARG_NAME_RE.match(part))]
        found.append((name, is_call, args))
    return found


def _unknown(body: str, schemas: dict[str, dict]) -> list[str]:
    """Backticked names that look like tools but aren't on the server, and
    call arguments the named tool doesn't take."""
    vocabulary = set(RESULT_FIELDS)
    for schema in schemas.values():
        for prop, spec in schema.get("properties", {}).items():
            vocabulary.add(prop)
            vocabulary.update(str(v) for v in spec.get("enum", ()))
    problems = []
    for name, is_call, args in _mentions(body):
        if name in schemas:
            params = schemas[name].get("properties", {})
            problems += [f"{name}({arg}=...): no such argument" for arg in args if arg not in params]
        elif is_call:
            problems.append(f"{name}(...): no such tool")
        elif "_" in name and name not in vocabulary:
            problems.append(f"`{name}`: not a tool, argument or result field")
    return problems


@pytest.fixture(scope="module")
def server_tools() -> dict:
    async def fetch():
        async with Client(build_server()) as client:
            return {tool.name: tool for tool in (await client.list_tools()).tools}

    return asyncio.run(fetch())


@pytest.fixture(scope="module")
def tool_schemas(server_tools) -> dict[str, dict]:
    return {name: tool.input_schema for name, tool in server_tools.items()}


# ── AC5: one directory per skill, frontmatter both clients accept ───────────


def test_plugin_has_exactly_the_six_skills():
    assert sorted(p.name for p in SKILLS_DIR.iterdir() if p.is_dir()) == sorted(SKILLS)
    for name in SKILLS:
        assert (SKILLS_DIR / name / "SKILL.md").is_file()


@pytest.mark.parametrize("name", SKILLS)
def test_frontmatter_is_name_and_description_only(name):
    meta, body = _split(SKILLS_DIR / name / "SKILL.md")
    assert set(meta) == {"name", "description"}, "only fields both Claude Code and Codex accept"
    assert meta["name"] == name
    assert NAME_RE.match(meta["name"])
    description = meta["description"]
    assert isinstance(description, str) and description.strip()
    assert len(description) <= MAX_DESCRIPTION, f"description is {len(description)} chars"
    assert "<" not in description and ">" not in description
    assert 40 <= len(body.splitlines()) <= 160, "keep each skill focused"


# ── AC5: every tool a skill names is on the server ───────────────────────────


@pytest.mark.parametrize("name", SKILLS)
def test_every_tool_a_skill_names_is_on_the_server(name, tool_schemas):
    body = _body(name)
    assert {n for n, _, _ in _mentions(body)} & set(tool_schemas), "the skill names no server tool"
    assert _unknown(body, tool_schemas) == []


def test_tool_check_catches_a_misspelt_tool_and_a_wrong_argument(tool_schemas):
    body = (
        "Call `get_filling_section(ticker, form, item)`, then `get_finance_statements`, "
        "then `get_latest_8k(ticker, items=\"2.02\")`. Read `next_offset`, pick `risk_10k`."
    )
    assert _unknown(body, tool_schemas) == [
        "get_filling_section(...): no such tool",
        "`get_finance_statements`: not a tool, argument or result field",
        "get_latest_8k(items=...): no such argument",
    ]


def test_every_server_tool_is_used_by_some_skill(tool_schemas):
    used = {n for name in SKILLS for n, _, _ in _mentions(_body(name))}
    assert set(tool_schemas) - used == set()


# ── AC6: the app prompts' analysis rules ─────────────────────────────────────


def _verifies_figures(body: str) -> bool:
    """One paragraph tells the model to run verify_figures on its draft and
    fix or flag each mismatch before answering."""
    return any(
        "`verify_figures" in p and all(w in p for w in ("draft", "before you answer", "fix or flag", "`mismatch`"))
        for p in _paragraphs(body)
    )


def _pages_sections(body: str) -> bool:
    """One paragraph tells the model to page through get_filing_section by
    next_offset and never fetch a whole filing."""
    return any(
        "`get_filing_section(" in p and "`next_offset`" in p and "offset=next_offset" in p and "whole filing" in p
        for p in _paragraphs(body)
    )


def _cites_filings(body: str) -> bool:
    """One paragraph tells the model to cite form, filing date and accession."""
    return any(
        re.search(r"\bcite\b", p, re.IGNORECASE) and all(w in p for w in ("form", "filing date", "accession"))
        for p in _paragraphs(body)
    )


def _forbids_invention(body: str) -> bool:
    lowered = body.lower()
    return "never invent" in lowered and "unavailable" in lowered


@pytest.mark.parametrize("name", FIGURE_SKILLS)
def test_figure_skills_verify_the_draft_and_fix_or_flag_mismatches(name):
    assert _verifies_figures(_body(name))


@pytest.mark.parametrize("name", FILING_SKILLS)
def test_filing_skills_page_through_sections(name):
    assert _pages_sections(_body(name))


@pytest.mark.parametrize("name", FILING_SKILLS)
def test_filing_skills_cite_form_date_and_accession(name):
    assert _cites_filings(_body(name))


@pytest.mark.parametrize("name", SKILLS)
def test_skills_forbid_invented_figures_and_report_missing_data(name):
    assert _forbids_invention(_body(name))


@pytest.mark.parametrize("body", [
    # No rules at all.
    "Call `get_filing_section(ticker, form, item)` and summarise it with figures.",
    # The rules' words, but split across paragraphs or missing a part.
    "Run `verify_figures` on your draft.\n\nFix or flag every `mismatch` before you answer.\n\n"
    "Page through `get_filing_section(ticker, form, item, offset)` with `next_offset`.\n\n"
    "Cite the accession.\n\nDon't invent figures.",
])
def test_rule_checks_reject_a_skill_without_the_rules(body):
    assert not _verifies_figures(body)
    assert not _pages_sections(body)
    assert not _cites_filings(body)
    assert not _forbids_invention(body)


# ── The server's limits, items and timeframes, as the skills state them ──────

CHANGES_LIMIT = inspect.signature(format_changes).parameters["limit"].default
# How a skill words each character limit -> the server constant it states.
CHAR_LIMITS = {
    "at most": PAGE_CHARS,  # one page of get_filing_section / get_latest_8k
    "about": CHANGES_LIMIT,  # get_section_changes' bound
    "up to": mcp_server.MAX_VERIFY_CHARS,  # verify_figures' longest text
}
_CHAR_COUNT_RE = re.compile(r"\b(at\s+most|about|up\s+to|[\w-]+)\s+([\d,]+)\s+characters")


def _skill_file(name: str) -> str:
    return (SKILLS_DIR / name / "SKILL.md").read_text()


def _char_limits(text: str) -> list[tuple[str, int]]:
    """Each '<wording> N characters' in ``text``: (wording, N)."""
    return [(" ".join(m.group(1).split()), int(m.group(2).replace(",", ""))) for m in _CHAR_COUNT_RE.finditer(text)]


def _table(body: str, first_header: str) -> tuple[list[str], list[list[list[str]]]]:
    """The markdown table whose header row starts with ``first_header``: its
    header cells, and per row the backticked codes in each cell."""
    lines = body.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {first_header} |"))
    header = [cell.strip() for cell in lines[start].strip().strip("|").split("|")]
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([_CODE_SPAN_RE.findall(cell) for cell in line.strip().strip("|").split("|")])
    return header, rows


@pytest.mark.parametrize("name", SKILLS)
def test_every_character_limit_a_skill_states_is_the_servers(name):
    text = _skill_file(name)
    stated = _char_limits(text)

    assert [wording for wording, _ in stated if wording not in CHAR_LIMITS] == []
    assert [(w, n) for w, n in stated if n != CHAR_LIMITS[w]] == []


def test_the_skills_state_each_limit_where_it_applies():
    for name in FILING_SKILLS:
        assert ("at most", PAGE_CHARS) in _char_limits(_body(name)), name
    assert ("about", CHANGES_LIMIT) in _char_limits(_body("filing-changes"))
    verify = _body("verify-figures")
    assert ("up to", mcp_server.MAX_VERIFY_CHARS) in _char_limits(verify) and "in parts" in verify


def test_the_limit_check_catches_a_stale_number():
    stale = "Each call returns at most 8,000 characters. Pass up to 100,000 characters."
    assert [(w, n) for w, n in _char_limits(stale) if n != CHAR_LIMITS[w]] == [("at most", 8_000), ("up to", 100_000)]


def test_the_section_changes_bound_in_the_tool_description_is_the_cores(server_tools):
    assert f"about {CHANGES_LIMIT:,} characters" in server_tools["get_section_changes"].description


def test_filing_review_item_table_is_the_servers():
    header, rows = _table(_body("filing-review"), "Topic")
    assert header[1:4] == ["10-K", "10-Q", "20-F"]
    forms = ("10-K", "10-Q", "20-F")

    stated_types: set[str] = set()
    for _topic, *items, types in rows:
        row = dict(zip(forms, items))
        for form, codes in row.items():
            assert set(codes) <= set(mcp_server.SECTION_ITEMS[form]), (form, codes)
        for analysis_type in types:
            stated_types.add(analysis_type)
            form = mcp_server.ANALYSIS_FORMS[analysis_type]
            source = mcp_server._SOURCE_CALLS[analysis_type]
            if "get_filing_section" in source:  # the row's item is where the analysis reads
                assert f"form='{form}', item='{row[form][0]}'" in source, analysis_type
            if form == "10-K":  # and its 20-F item, if any, is where a 20-F filer's miss reads
                twentyf = mcp_server.TWENTYF_SOURCE_ITEMS.get(analysis_type)
                assert row["20-F"] == ([twentyf] if twentyf else []), analysis_type

    assert stated_types == {t for t, form in mcp_server.ANALYSIS_FORMS.items() if form != "8-K"}
    assert {code for *_, twentyf, _types in rows for code in twentyf} == set(mcp_server.SECTION_ITEMS["20-F"])


def test_filing_changes_item_table_is_the_cores():
    header, rows = _table(_body("filing-changes"), "Section")
    assert header[1:] == ["10-K item", "10-Q item"]

    for column, form in ((1, "10-K"), (2, "10-Q")):
        assert {code for row in rows for code in row[column]} == set(SECTION_CHANGE_ITEMS[form])


_FORM_ITEM_RE = re.compile(r"\b(10-K|10-Q|20-F)\b[^`|]{0,12}?\bitem `([0-9A-Z]+)`")
_QUOTED_ARG_RE = re.compile(r'`(get_cached_analysis|get_financial_statement)\(ticker, "(\w+)"\)`')


@pytest.mark.parametrize("name", SKILLS)
def test_items_analysis_types_and_statements_a_skill_names_are_the_servers(name):
    body = _body(name)
    valid = {"get_cached_analysis": mcp_server.ANALYSIS_FORMS, "get_financial_statement": mcp_server.STATEMENTS}

    assert [(f, i) for f, i in _FORM_ITEM_RE.findall(body) if i not in mcp_server.SECTION_ITEMS[f]] == []
    assert [(tool, arg) for tool, arg in _QUOTED_ARG_RE.findall(body) if arg not in valid[tool]] == []


def test_the_item_check_catches_a_wrong_item():
    assert _FORM_ITEM_RE.findall("read the 10-Q MD&A (item `7`)") == [("10-Q", "7")]


def test_the_timeframes_are_the_analyzers(server_tools):
    description = server_tools["get_multi_timeframe_analysis"].description
    skill = _skill_file("technical-read")

    for text in (description, skill):
        assert "monthly" not in text.lower()
        for name in MultiTimeframeAnalyzer.TIMEFRAMES:
            assert name.lower() in text.lower(), name
    for spec in MultiTimeframeAnalyzer.TIMEFRAMES.values():
        assert f"{spec['interval']} bars over {spec['period']}" in description


@pytest.mark.parametrize("name", [n for n in SKILLS if "`get_cached_analysis" in _body(n)])
def test_skills_skip_the_cache_after_a_no_cache_answer(name):
    """A plugin install usually has no cache: after the server's first "No
    local analysis cache" answer the skill goes straight to the source."""
    assert any(
        '"No local analysis cache"' in p and "skip `get_cached_analysis`" in p for p in _paragraphs(_body(name))
    )
