"""The planner path must not fail a query.

Bug: the planner prompt never told the model the step cap, so Claude Haiku
returned a valid 17-step plan for a multi-part NVDA question. Claude's native
JSON-schema mode moves ``maxItems`` into the field description, so nothing
stopped it, and ``QueryPlan`` validation raised ``OutputParserException``
("List should have at most 15 items") out of ``planner_node``; the user saw
"Error processing your query". The cap is now in the prompt, an over-long plan
is trimmed instead of rejected, and any planning failure answers the query on
the ReAct path.

Claude is faked at its transport boundary (``_generate`` / ``_agenerate``); the
structured-output chain, parsers, planner and graph are the real ones.
"""

import json
import logging

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agents.graph import analyst_graph
from agents.graph.analyst_graph import create_planning_agent, dispatch_steps
from agents.planner import MAX_PLAN_STEPS, QueryPlan, QueryPlanner
from api.llm_concurrency import LLMBudgetExceeded
from tests.conftest import model_where

QUERY = (
    "Jensen Huang is back as CEO. How does that change NVDA's outlook against its "
    "latest earnings release, and what is the chart saying after this week's 31% swing?"
)


class ScriptedClaude(ChatAnthropic):
    """A real ChatAnthropic whose API call returns the next scripted reply."""

    replies: list = Field(default_factory=list)
    prompts: list = Field(default_factory=list)

    def _reply(self, messages) -> ChatResult:
        self.prompts.append(messages[-1].content)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.replies.pop(0)))])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._reply(messages)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._reply(messages)


def _claude(*replies: str) -> ScriptedClaude:
    model = model_where(provider="anthropic")
    return ScriptedClaude(model=model.id, api_key="test-key", replies=list(replies))


def _step(step_id: int, depends_on: list[int] | None = None) -> dict:
    return {
        "id": step_id,
        "action": f"lookup {step_id}",
        "tool": "get_stock_info",
        "rationale": "needed",
        "depends_on": depends_on or [],
        "args": [],
    }


def _over_long_completion() -> str:
    """A plan two steps over the cap (17 at the default of 15) whose kept
    steps point at the steps that get dropped."""
    total = MAX_PLAN_STEPS + 2
    steps = [_step(i) for i in range(1, total + 1)]
    steps[2]["depends_on"] = [1, MAX_PLAN_STEPS + 1]  # step 3: one kept, one dropped
    steps[MAX_PLAN_STEPS - 1]["depends_on"] = [MAX_PLAN_STEPS + 2]  # last kept step
    return json.dumps({
        "query_type": "complex",
        "requires_planning": True,
        "steps": steps,
        "synthesis_approach": "combine",
    })


_CLASSIFIED_COMPLEX = json.dumps(
    {"complexity": "complex", "reasoning": "several tools", "estimated_tools": 5}
)


# ── AC1: the prompt states the cap ───────────────────────────────────────────


def test_planner_prompt_states_the_step_cap():
    llm = _claude(_over_long_completion())
    QueryPlanner(llm, "NVDA").create_plan(QUERY)
    assert f"at most {MAX_PLAN_STEPS} steps" in llm.prompts[0]
    assert "merge related lookups" in llm.prompts[0]


def test_planner_prompt_cap_follows_max_plan_steps(monkeypatch):
    from agents import planner as planner_module

    monkeypatch.setattr(planner_module, "MAX_PLAN_STEPS", 4)
    llm = _claude(json.dumps({"query_type": "complex", "requires_planning": True, "steps": []}))
    QueryPlanner(llm, "NVDA").create_plan(QUERY)
    assert "at most 4 steps" in llm.prompts[0]


def test_claude_schema_carries_the_cap_and_structured_args():
    """What Claude's native JSON-schema mode actually receives: the cap
    survives (as description text) and step args are name/value objects, not
    a free-form dict, which the transform would flatten to an empty object."""
    from agents.llm_factory import structured_llm

    runnable = structured_llm(_claude(), QueryPlan)
    schema = runnable.first.kwargs["output_config"]["format"]["schema"]
    assert f"maxItems: {MAX_PLAN_STEPS}" in schema["properties"]["steps"]["description"]

    step_ref = schema["properties"]["steps"]["items"]["$ref"].rsplit("/", 1)[-1]
    args = schema["$defs"][step_ref]["properties"]["args"]
    arg_ref = args["items"]["$ref"].rsplit("/", 1)[-1]
    assert set(schema["$defs"][arg_ref]["properties"]) == {"name", "value"}


# ── AC2: an over-long plan is trimmed, not rejected ──────────────────────────


def test_over_long_completion_is_trimmed_with_dependencies_pruned(caplog):
    llm = _claude(_over_long_completion())
    with caplog.at_level(logging.WARNING, logger="agents.planner"):
        plan = QueryPlanner(llm, "NVDA").create_plan(QUERY)

    assert [s.id for s in plan.steps] == list(range(1, MAX_PLAN_STEPS + 1))
    assert plan.steps[2].depends_on == [1]
    assert plan.steps[-1].depends_on == []
    assert any(
        str(MAX_PLAN_STEPS + 2) in r.getMessage() and r.levelno == logging.WARNING
        for r in caplog.records
    )


def test_plan_within_cap_is_untouched(caplog):
    steps = [_step(i) for i in range(1, MAX_PLAN_STEPS + 1)]
    steps[1]["depends_on"] = [99]  # unrelated to trimming: left as the model wrote it
    with caplog.at_level(logging.WARNING, logger="agents.planner"):
        plan = QueryPlan(query_type="complex", requires_planning=True, steps=steps)
    assert len(plan.steps) == MAX_PLAN_STEPS
    assert plan.steps[1].depends_on == [99]
    assert not caplog.records


# ── AC3: planning failure answers on the ReAct path ──────────────────────────


async def test_unparseable_plan_falls_back_to_react_agent():
    llm = _claude(_CLASSIFIED_COMPLEX, "this is not a plan", "Answer from the ReAct agent.")
    agent = create_planning_agent(ticker="NVDA", llm=llm)

    result = await agent.invoke({"messages": [HumanMessage(content=QUERY)]})

    assert result["messages"][-1].content == "Answer from the ReAct agent."
    assert llm.replies == []  # router, planner, then ReAct: no synthesizer call


async def test_fallback_is_visible_in_the_stream():
    llm = _claude(_CLASSIFIED_COMPLEX, "{\"steps\": \"nope\"}", "ReAct answer.")
    agent = create_planning_agent(ticker="NVDA", llm=llm)

    events = [e async for e in agent.stream({"messages": [HumanMessage(content=QUERY)]})]

    nodes = [e["node"] for e in events if e["type"] == "node"]
    assert nodes == ["router", "planner", "react_agent"]
    assert events[-1] == {"type": "response", "message": "ReAct answer."}


class _Planner:
    """QueryPlanner stand-in whose create_plan returns or raises a fixed value."""

    def __init__(self, outcome):
        self._outcome = outcome

    def create_plan(self, query):
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


def _state() -> dict:
    return {"messages": [HumanMessage(content=QUERY)], "ticker": "NVDA", "query_complexity": "complex"}


async def test_missing_plan_routes_to_react_agent():
    # Some providers' structured output yields None instead of raising.
    out = await analyst_graph.create_planner_node(_Planner(None))(_state())
    assert out["plan"] is None
    assert dispatch_steps(out) == ["react_agent"]


async def test_budget_refusal_during_planning_is_not_swallowed():
    node = analyst_graph.create_planner_node(_Planner(LLMBudgetExceeded(5)))
    with pytest.raises(LLMBudgetExceeded):
        await node(_state())


def test_empty_plan_still_goes_straight_to_synthesizer():
    plan = QueryPlan(query_type="complex", requires_planning=True, steps=[])
    assert dispatch_steps({"plan": plan, "query_complexity": "complex"}) == ["synthesizer"]
