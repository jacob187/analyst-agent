"""Planned steps pass their tool arguments (issue #59).

The plan worker used to call every tool as ``ainvoke("")``, so research tools
searched for the ticker with no topic and ``get_8k_item`` always returned Item
2.02. These tests run the real compiled graph (router -> planner -> worker ->
reconciler -> synthesizer) with a scripted chat model at the LLM boundary and
fakes at the Tavily / EDGAR boundaries, so the real structured-output parsing,
step dispatch, argument validation and tool bodies all run.
"""

import logging
from datetime import date

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from agents.graph.analyst_graph import create_planning_workflow, create_worker_node
from agents.llm_factory import structured_llm
from agents.model_registry import get_all_models
from agents.planner import AnalysisStep, QueryPlan
from agents.tools import research_tools
from agents.tools.tool_args import DaysArgs, EightKItemArgs, QueryArgs
from tests.sec_fakes import FakeEdgar, FakeEightK, FakeFiling

TICKER = "AAPL"


class _ScriptedLLM(FakeMessagesListChatModel):
    """Chat model faked at the boundary: answers each call with the next
    scripted message and records every prompt it receives.

    ``with_structured_output`` binds the schema as a tool and parses the
    message's tool call, so scripting a ``QueryPlan`` tool call drives the
    planner's real parsing.
    """

    prompts: list[str] = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.prompts.append("\n".join(str(m.content) for m in messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


def _tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


def _llm(steps: list[dict]) -> _ScriptedLLM:
    """Router says "complex", the planner returns ``steps``, the synthesizer answers."""
    return _ScriptedLLM(
        prompts=[],
        responses=[
            _tool_call(
                "QueryClassification",
                {"complexity": "complex", "reasoning": "needs tools", "estimated_tools": 2},
            ),
            _tool_call(
                "QueryPlan",
                {
                    "query_type": "complex",
                    "requires_planning": True,
                    "steps": steps,
                    "synthesis_approach": "combine",
                },
            ),
            AIMessage(content="Final answer."),
        ],
    )


def _step(step_id: int, tool: str, args: list[dict] | None = None) -> dict:
    step = {"id": step_id, "action": f"run {tool}", "tool": tool, "rationale": "test", "depends_on": []}
    if args is not None:
        step["args"] = args
    return step


async def _run(llm: _ScriptedLLM, query: str) -> dict:
    workflow = create_planning_workflow(llm, TICKER, tavily_api_key="fake-key")
    return await workflow.ainvoke(
        {
            "messages": [HumanMessage(content=query)],
            "ticker": TICKER,
            "query_complexity": "",
            "classification": None,
            "plan": None,
            "step_results": {},
            "conflicts": [],
            "final_response": "",
        }
    )


class _FakeTavilySearch:
    """Tavily's search client at the external-API boundary."""

    queries: list[str] = []

    def __init__(self, **kwargs):
        pass

    def invoke(self, payload):
        type(self).queries.append(payload["query"])
        return {"answer": "An answer.", "results": [{"title": "t", "url": "https://example.com", "content": "c"}]}


@pytest.fixture
def tavily(monkeypatch):
    _FakeTavilySearch.queries = []
    research_tools._research_cache.clear()
    monkeypatch.setattr(research_tools, "TavilySearch", _FakeTavilySearch)
    yield _FakeTavilySearch
    research_tools._research_cache.clear()


@pytest.fixture
def edgar(monkeypatch):
    """An in-memory EDGAR whose latest 8-K holds items 1.01, 2.02 and 5.02."""
    items = {item: f"text for item {item}" for item in ("1.01", "2.02", "5.02")}
    filing = FakeFiling(
        "8-K", "0000320193-26-000121", date(2026, 1, 30), FakeEightK(items, True, "2026-01-30"),
    )
    FakeEdgar(filings={"8-K": [filing]}).install(monkeypatch)


# ── The worker passes each step's planned arguments ──────────────────────────


async def test_planned_web_search_reaches_tavily_with_the_planned_query(tavily):
    llm = _llm([_step(1, "web_search", [{"name": "query", "value": "AI chip export controls"}])])

    state = await _run(llm, "How exposed is Apple to chip export rules?")

    assert tavily.queries == [f"{TICKER} company AI chip export controls"]
    assert not state["step_results"][1]["error"]


async def test_planned_get_8k_item_returns_the_planned_item(edgar):
    llm = _llm([_step(1, "get_8k_item", [{"name": "item", "value": "5.02"}])])

    state = await _run(llm, "Did any executives leave in the latest 8-K?")

    assert state["step_results"][1]["raw"] == "text for item 5.02"


async def test_planned_argument_aliases_go_through_the_tool_schema(tavily):
    # The tool's schema maps aliases (``topic`` -> ``query``) and drops extras.
    llm = _llm([
        _step(1, "web_search", [{"name": "topic", "value": "buybacks"}, {"name": "ticker", "value": "MSFT"}])
    ])

    await _run(llm, "What is Apple doing with cash?")

    assert tavily.queries == [f"{TICKER} company buybacks"]


# ── Fallbacks when the plan leaves the arguments empty ───────────────────────


async def test_query_tool_without_planned_args_searches_the_users_question(tavily):
    question = "What are analysts saying about Apple's services growth?"
    llm = _llm([_step(1, "web_search")])

    await _run(llm, question)

    assert tavily.queries == [f"{TICKER} company {question}"]


async def test_blank_planned_query_also_falls_back_to_the_users_question(tavily):
    question = "Latest news on Apple's AI strategy?"
    llm = _llm([_step(1, "web_search", [{"name": "query", "value": "  "}])])

    await _run(llm, question)

    assert tavily.queries == [f"{TICKER} company {question}"]


async def test_get_8k_item_without_planned_args_falls_back_to_the_default_item(edgar):
    llm = _llm([_step(1, "get_8k_item")])

    state = await _run(llm, "Summarize the latest 8-K.")

    assert state["step_results"][1]["raw"] == "text for item 2.02"


# ── The planner is told each tool's arguments, derived from its schema ───────


async def test_planner_prompt_lists_tool_arguments_from_the_tool_schemas(tavily):
    llm = _llm([])

    await _run(llm, "Give me a full due diligence report.")

    planner_prompt = next(p for p in llm.prompts if "decompose" in p)
    section = planner_prompt.split("TOOL ARGUMENTS", 1)[1].split("USER QUERY", 1)[0]
    for tool_name, schema, field in (
        ("web_search", QueryArgs, "query"),
        ("get_8k_item", EightKItemArgs, "item"),
        ("get_briefing_history", DaysArgs, "days"),
    ):
        description = schema.model_fields[field].description
        assert f"{tool_name}: {field} — {description}" in section
    # Tools that take no arguments aren't listed as taking any.
    assert "get_stock_info" not in section


# ── The plan schema survives every provider's structured-output mode ─────────


def _objects(schema: dict):
    """Every object-typed node in a JSON schema, including $defs."""
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from _objects(value)
    elif isinstance(schema, list):
        for item in schema:
            yield from _objects(item)


def test_plan_schema_has_no_open_objects():
    # OpenAI strict mode rejects ``additionalProperties: true`` and Claude's
    # json_schema mode closes every object, so an open ``dict`` field could
    # never carry arguments. Every object must declare its properties.
    for node in _objects(QueryPlan.model_json_schema()):
        assert node.get("properties"), node
        assert node.get("additionalProperties") is not True, node


def test_claude_structured_output_keeps_the_step_argument_fields():
    model_id = next(m.id for m in get_all_models() if m.provider == "anthropic")
    llm = ChatAnthropic(model=model_id, api_key="test-key")
    schema = structured_llm(llm, QueryPlan).first.kwargs["output_config"]["format"]["schema"]

    step = schema["$defs"]["AnalysisStep"]
    assert "args" in step["properties"]
    argument = schema["$defs"][step["properties"]["args"]["items"]["$ref"].rsplit("/", 1)[1]]
    assert set(argument["properties"]) == {"name", "value"}


def test_step_args_convert_to_a_dict_with_later_names_winning():
    step = AnalysisStep(
        id=1,
        action="a",
        tool="get_8k_item",
        rationale="r",
        args=[{"name": "item", "value": "1.01"}, {"name": " item ", "value": 5.02}],
    )
    assert step.args_dict() == {"item": "5.02"}


# ── Argument values are coerced by the tool's schema, or dropped if invalid ──


def test_numeric_arg_value_is_accepted():
    # Providers without strict schema adherence may send the value unquoted.
    step = AnalysisStep(
        id=1, action="a", tool="get_8k_item", rationale="r", args=[{"name": "item", "value": 5.02}]
    )
    assert step.args[0].value == "5.02"


class _LimitArgs(BaseModel):
    limit: int = 10


async def _top_holders(limit: int = 10) -> str:
    return f"top {limit} holders"


async def _run_worker_step(args: list[dict]) -> dict:
    tool = StructuredTool.from_function(
        coroutine=_top_holders,
        name="get_top_holders",
        description="Largest institutional holders.",
        args_schema=_LimitArgs,
    )
    step = AnalysisStep(id=1, action="look it up", tool=tool.name, rationale="needed", args=args)
    worker = create_worker_node({tool.name: tool})
    return (await worker({"step": step, "query": "who holds it?"}))["step_results"][1]


async def test_string_arg_value_is_coerced_by_the_tool_schema():
    assert (await _run_worker_step([{"name": "limit", "value": "3"}]))["raw"] == "top 3 holders"


async def test_invalid_args_fall_back_to_the_tool_defaults(caplog):
    with caplog.at_level(logging.WARNING, logger="agents.graph.analyst_graph"):
        result = await _run_worker_step([{"name": "limit", "value": "lots"}])

    assert result["error"] is None
    assert result["raw"] == "top 10 holders"
    assert any("get_top_holders" in r.getMessage() for r in caplog.records)
