"""Chat tool ``get_section_changes``: what changed in Risk Factors / MD&A
since the previous 10-K or 10-Q.

The real tool runs the real ``filing_changes`` over the in-memory EDGAR in
tests/sec_fakes.py. The tool makes no LLM call, so it is built with a chat
model that raises on any call.
"""

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import StructuredTool

from agents.prompts import TOOL_CAPABILITIES
from agents.sec_workflow import analysis_cache
from agents.sec_workflow.section_changes import SECTION_CHANGE_ITEMS, filing_changes, format_changes
from agents.tools.sec_tools import create_sec_tools
from agents.tools.tool_args import SECTION_FORMS, SecSectionArgs
from tests.sec_fakes import CountingChatModel, FakeEdgar, tenk, tenq
from tests.test_planner_tool_args import _llm, _run, _step

TICKER = "TSTC"
K1, K2 = "0000320193-24-000101", "0000320193-25-000102"
Q1, Q2 = "0000320193-26-000111", "0000320193-26-000222"

SUPPLY = (
    "We depend on a limited number of suppliers in Asia for components used in our "
    "products, and a disruption at any of them could delay shipments and reduce net sales."
)
FX = (
    "Our international operations expose us to fluctuations in foreign currency exchange "
    "rates, which could reduce reported revenue and gross margin."
)
AI_REG = (
    "New rules governing artificial intelligence in the European Union may require us to "
    "change how our assistant features are trained, disclosed and offered to users."
)
DEBT = "As of fiscal year end we had $1.2 billion of term debt outstanding at floating rates."
DEBT_EDITED = DEBT.replace("$1.2 billion", "$1.4 billion")


def _text(*paragraphs: str) -> str:
    return "\n\n".join(paragraphs)


class _NoCallChatModel(BaseChatModel):
    """A chat model at the LLM boundary that fails any call."""

    @property
    def _llm_type(self) -> str:
        return "no-call-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("get_section_changes must not call the LLM")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("get_section_changes must not call the LLM")


@pytest.fixture(autouse=True)
def _fresh_caches():
    analysis_cache.clear_caches()
    yield
    analysis_cache.clear_caches()


@pytest.fixture
def edgar(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", _text(SUPPLY, FX, DEBT), mda="Revenue grew 5%."))
    fake.publish(tenk(K2, "2025-11-01", _text(SUPPLY, DEBT_EDITED, AI_REG), mda="Revenue grew 5%."))
    fake.publish(tenq(Q1, "2026-02-01", SUPPLY, mda=_text(FX, "Services revenue grew 12%.")))
    fake.publish(tenq(Q2, "2026-05-01", SUPPLY, mda=_text(FX, "Services revenue grew 14%.")))
    return fake.install(monkeypatch)


def _tool(llm: BaseChatModel | None = None) -> StructuredTool:
    tools = {t.name: t for t in create_sec_tools(TICKER, llm or _NoCallChatModel())}
    return tools["get_section_changes"]


# ── the comparison, with no LLM call ─────────────────────────────────────────


async def test_the_no_call_model_raises_when_invoked():
    with pytest.raises(AssertionError, match="must not call the LLM"):
        await _NoCallChatModel().ainvoke("hi")


@pytest.mark.parametrize(("form", "item"), [("10-K", "1A"), ("10-K", "7"), ("10-Q", "1A"), ("10-Q", "2")])
async def test_returns_the_formatted_changes_without_calling_the_llm(edgar, form, item):
    out = await _tool().ainvoke({"form": form, "item": item})

    assert out == format_changes(filing_changes(TICKER, form, item))
    assert out.startswith(f"Changes in {TICKER} {form} Item {item}")


async def test_lists_both_filings_and_each_change(edgar):
    out = await _tool().ainvoke({"form": "10-K", "item": "1A"})

    assert f"Current: 10-K filed 2025-11-01 (accession {K2})" in out
    assert f"Previous: 10-K filed 2024-11-01 (accession {K1})" in out
    assert "Changes: 1 added, 1 removed, 1 modified" in out
    assert f"[Added] {AI_REG}" in out
    assert f"[Removed] {FX}" in out
    assert f"Before: {DEBT}\nAfter: {DEBT_EDITED}" in out


async def test_10q_mda_compares_the_two_latest_10qs(edgar):
    out = await _tool().ainvoke({"form": "10-Q", "item": "2"})

    assert f"Current: 10-Q filed 2026-05-01 (accession {Q2})" in out
    assert f"Previous: 10-Q filed 2026-02-01 (accession {Q1})" in out
    assert "After: Services revenue grew 14%." in out


async def test_no_args_compare_the_10k_risk_factors(edgar):
    for args in ("", {}):
        assert (await _tool().ainvoke(args)).startswith(f"Changes in {TICKER} 10-K Item 1A")


# ── lenient arguments ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("args", "heading"),
    [
        ({"form": "10q", "item": "item 2"}, "10-Q Item 2"),
        ({"form": " 10 k ", "item": "1a"}, "10-K Item 1A"),
        ({"form": "10-q"}, "10-Q Item 1A"),
        ({"item": 7}, "10-K Item 7"),
        ({"form": None, "item": ""}, "10-K Item 1A"),
        ({"form": "10-Q", "item": "2", "ticker": "NVDA", "filing": "latest"}, "10-Q Item 2"),
        ("10-Q", "10-Q Item 1A"),  # a bare string is the first field, the form
    ],
)
async def test_loose_spellings_and_extra_args_are_accepted(edgar, args, heading):
    out = await _tool().ainvoke(args)

    assert out.startswith(f"Changes in {TICKER} {heading}")


def test_schema_advertises_the_comparable_forms():
    assert list(SECTION_FORMS) == list(SECTION_CHANGE_ITEMS)
    form = SecSectionArgs.model_json_schema()["properties"]["form"]
    assert form["enum"] == ["10-K", "10-Q"] and form["default"] == "10-K"


# ── refusals and failures are strings, not exceptions ────────────────────────


@pytest.mark.parametrize(
    ("args", "named"),
    [
        ({"form": "10-K", "item": "2"}, "10-K Item 2"),
        ({"form": "10-Q", "item": "7"}, "10-Q Item 7"),
        ({"form": "10-K", "item": "1C"}, "10-K Item 1C"),
        ({"form": "8-K", "item": "1A"}, "8-K Item 1A"),
        ({"form": "20-F", "item": "3"}, "20-F Item 3"),
        ("margins", "MARGINS Item 1A"),
    ],
)
async def test_an_invalid_form_item_pair_names_the_valid_ones_without_asking_edgar(edgar, args, named):
    out = await _tool().ainvoke(args)

    assert out.startswith(f"Cannot compare {named}")
    assert "10-K item 1A or 7" in out and "10-Q item 1A or 2" in out
    assert edgar.companies == 0 and edgar.requests == 0


async def test_no_previous_filing_returns_the_reason(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", SUPPLY))
    fake.install(monkeypatch)

    out = await _tool().ainvoke({"form": "10-K", "item": "1A"})

    assert "10-K filing before the latest" in out


async def test_an_edgar_failure_is_reported_in_the_tools_voice(monkeypatch):
    FakeEdgar(outage=RuntimeError("EDGAR is down")).install(monkeypatch)

    out = await _tool().ainvoke({"form": "10-K", "item": "7"})

    assert out.startswith(f"Failed to compare 10-K Item 7 for {TICKER}: ")
    assert "EDGAR is down" in out


# ── wiring ───────────────────────────────────────────────────────────────────


def test_is_a_structured_tool_with_the_section_schema():
    tool = _tool(CountingChatModel())

    assert isinstance(tool, StructuredTool)
    assert tool.args_schema is SecSectionArgs


@pytest.mark.parametrize("name", [t.name for t in create_sec_tools(TICKER, CountingChatModel())])
def test_tool_capabilities_lists_every_sec_tool(name):
    assert f"- {name}:" in TOOL_CAPABILITIES


async def test_a_planned_step_passes_form_and_item(edgar):
    llm = _llm([
        _step(1, "get_section_changes", [{"name": "form", "value": "10-Q"}, {"name": "item", "value": "2"}])
    ])

    state = await _run(llm, "What changed in MD&A since the last 10-Q?")

    result = state["step_results"][1]
    assert not result["error"]
    assert result["raw"].startswith("Changes in AAPL 10-Q Item 2")
    assert f"accession {Q2}" in result["raw"]
