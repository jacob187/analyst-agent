"""The verifier node checks each answer's figures and streams the result (#60).

The real compiled graph runs on both paths (router -> ReAct agent, and
router -> planner -> worker -> reconciler -> synthesizer), with a scripted
chat model at the LLM boundary and the in-memory EDGAR from tests/sec_fakes.py
behind ``filing_facts``. TESTCO's FY2025 net sales are $420.0B and its net
income $102.0B.
"""

import logging
import threading
import time

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from agents.graph import analyst_graph
from agents.graph.analyst_graph import PlanningAgent, create_planning_workflow
from tests.sec_fakes import FakeEdgar, tenk, tenq

TICKER = "TSTC"
K1, Q3 = "0000320193-25-000101", "0000320193-26-000111"

# One right figure, one wrong figure, one figure no filing reports.
ANSWER = (
    "In fiscal 2025, net sales were $420.0 billion and net income was $110.0 billion. "
    "TESTCO shares closed at $227.52."
)


class _ScriptedLLM(FakeMessagesListChatModel):
    """Answers each call with the next scripted message; ``with_structured_output``
    parses the scripted tool call, so the router and planner parse for real."""

    def bind_tools(self, tools, **kwargs):
        return self


def _tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


def _llm(path: str, answer: str) -> _ScriptedLLM:
    if path == "simple":
        return _ScriptedLLM(responses=[
            _tool_call("QueryClassification",
                       {"complexity": "simple", "reasoning": "one lookup", "estimated_tools": 1}),
            AIMessage(content=answer),
        ])
    step = {"id": 1, "action": "look it up", "tool": "no_such_tool", "rationale": "test", "depends_on": []}
    return _ScriptedLLM(responses=[
        _tool_call("QueryClassification",
                   {"complexity": "complex", "reasoning": "needs tools", "estimated_tools": 2}),
        _tool_call("QueryPlan", {
            "query_type": "complex", "requires_planning": True, "steps": [step],
            "synthesis_approach": "combine",
        }),
        AIMessage(content=answer),
    ])


def _agent(path: str, answer: str) -> PlanningAgent:
    return PlanningAgent(create_planning_workflow(_llm(path, answer), TICKER), TICKER)


async def _events(agent: PlanningAgent) -> list[dict]:
    query = {"messages": [HumanMessage(content="How did TESTCO do in fiscal 2025?")]}
    return [event async for event in agent.stream(query)]


@pytest.fixture
def edgar(monkeypatch) -> FakeEdgar:
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", "risk", conditional=True))
    fake.publish(tenq(Q3, "2026-08-01", "risk", statements=True))
    return fake.install(monkeypatch)


@pytest.fixture(autouse=True)
def _drain_stalled_loads():
    """A facts load that outlived its check keeps running on its thread, and
    checks of the ticker skip until it ends: let it end before the next test."""
    yield
    deadline = time.monotonic() + 10
    while analyst_graph._stalled_loads and time.monotonic() < deadline:
        time.sleep(0.01)


PATHS = pytest.mark.parametrize("path", ["simple", "complex"])


@PATHS
async def test_figure_checks_follow_the_response(edgar, path):
    events = await _events(_agent(path, ANSWER))

    types = [e["type"] for e in events]
    assert types.count("response") == 1 and types.count("figure_checks") == 1
    assert types[-1] == "figure_checks"
    assert types.index("response") < types.index("figure_checks")
    # Nothing after the response may open a new status bubble in the client.
    assert "node" not in types[types.index("response"):]
    assert "error" not in types

    message = next(e["message"] for e in events if e["type"] == "response")
    checks = events[-1]["checks"]
    assert [(c["text"], c["status"]) for c in checks] == [
        ("$420.0 billion", "verified"), ("$110.0 billion", "mismatch"),
    ]
    assert all(message[c["start"]:c["end"]] == c["text"] for c in checks)
    assert checks[0] == {
        "text": "$420.0 billion", "start": message.index("$420.0"), "end": message.index("$420.0") + 14,
        "status": "verified", "concept": "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
        "label": "Net sales", "fiscal_period": "FY2025", "filing_value": 420e9, "form": "10-K",
        "accession": K1,
    }
    assert checks[1]["filing_value"] == 102e9


@PATHS
async def test_an_answer_with_no_statement_figures_sends_no_checks_and_loads_no_facts(edgar, path):
    events = await _events(_agent(path, "TESTCO shares closed at $227.52, up 2% on the day."))

    types = [e["type"] for e in events]
    assert "response" in types and "figure_checks" not in types
    assert edgar.companies == 0  # EDGAR never asked


@PATHS
async def test_figures_with_nothing_to_check_against_send_no_event(edgar, path):
    events = await _events(_agent(path, "In fiscal 2019, net sales were $260.2 billion."))

    assert "figure_checks" not in [e["type"] for e in events]


@PATHS
async def test_an_edgar_outage_leaves_the_answer_unchecked(monkeypatch, path, caplog):
    FakeEdgar(outage=RuntimeError("EDGAR returned 503")).install(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="agents.graph.analyst_graph"):
        events = await _events(_agent(path, ANSWER))

    types = [e["type"] for e in events]
    assert types[-1] == "response"
    assert "figure_checks" not in types and "error" not in types
    assert any("figure check skipped" in r.getMessage() and "503" in r.getMessage() for r in caplog.records)


@PATHS
async def test_a_slow_filing_load_times_out_without_failing_the_turn(edgar, monkeypatch, path, caplog):
    edgar.latency = 0.5  # every EDGAR filing-index lookup
    monkeypatch.setattr(analyst_graph, "FIGURE_CHECK_TIMEOUT", 0.05)

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="agents.graph.analyst_graph"):
        events = await _events(_agent(path, ANSWER))

    assert time.monotonic() - started < 0.5
    types = [e["type"] for e in events]
    assert types[-1] == "response"
    assert "figure_checks" not in types and "error" not in types
    assert any("figure check skipped" in r.getMessage() and "TimeoutError" in r.getMessage()
               for r in caplog.records)


async def test_a_load_still_running_after_its_timeout_is_not_stacked(edgar, monkeypatch, caplog):
    edgar.gate = threading.Event()  # the cold EDGAR load hangs until set
    monkeypatch.setattr(analyst_graph, "FIGURE_CHECK_TIMEOUT", 0.05)
    try:
        first = await _events(_agent("simple", ANSWER))
        assert edgar.companies == 1
        # The first load is still running: the next answer neither waits for
        # it nor starts another.
        monkeypatch.setattr(analyst_graph, "FIGURE_CHECK_TIMEOUT", 5.0)
        started = time.monotonic()
        with caplog.at_level(logging.INFO, logger="agents.graph.analyst_graph"):
            second = await _events(_agent("simple", ANSWER))
        assert time.monotonic() - started < 1.0
        assert edgar.companies == 1
    finally:
        edgar.gate.set()

    for events in (first, second):
        types = [e["type"] for e in events]
        assert types[-1] == "response"
        assert "figure_checks" not in types and "error" not in types
    assert any("still running" in r.getMessage() for r in caplog.records)

    deadline = time.monotonic() + 5
    while analyst_graph._stalled_loads and time.monotonic() < deadline:
        time.sleep(0.01)
    # Once it finishes, the next answer is checked (against what it loaded).
    third = await _events(_agent("simple", ANSWER))
    assert [c["status"] for c in third[-1]["checks"]] == ["verified", "mismatch"]
    assert edgar.companies == 1


async def test_another_companys_figure_in_the_answer_is_not_checked(edgar):
    answer = (
        "TESTCO's net income was $110.0 billion in FY2025. "
        "Microsoft's net income was $88.1 billion in FY2025."
    )

    events = await _events(_agent("simple", answer))

    assert [(c["text"], c["status"]) for c in events[-1]["checks"]] == [("$110.0 billion", "mismatch")]


async def test_invoke_returns_the_figure_checks(edgar):
    result = await _agent("simple", ANSWER).invoke(
        {"messages": [HumanMessage(content="How did TESTCO do in fiscal 2025?")]}
    )

    assert result["messages"][-1].content == ANSWER
    assert [c["status"] for c in result["figure_checks"]] == ["verified", "mismatch"]
