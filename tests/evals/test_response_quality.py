"""LLM-as-judge response quality evaluation.

Marker: eval_quality — uses a second LLM call to score agent responses.

Design: We invoke the agent, then ask a *different* model (with structured
output) to score the response on relevance, accuracy, and completeness. The
judge is independent of the model under test: `pick_judge_model` takes another
provider's model when a key for one is set, so a model never grades its own
answer. The judge sees what the agent saw (the tool outputs recorded as spans,
rendered by the benchmark's `render_evidence`) and the deterministic check of
the answer's dollar figures against the filing's XBRL statements, so accuracy
is scored against data rather than the judge's memory.

QualityScores is a Pydantic model that the judge LLM fills in. Scores are
1-5 (1=terrible, 5=excellent). We set minimum thresholds rather than
expecting perfection, because LLM-as-judge has inherent noise.

The judge prompt lives in agents/prompts/quality_judge.yaml with the other
judge prompt (benchmark_judge.yaml), per the repo rule that prompts are YAML.

The tests marked `eval_quality` call live LLMs (opt-in: `-m eval_quality`). The
unmarked ones at the bottom test the pure helpers and run keyless.
"""

import os
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from agents.model_registry import ModelDef, get_all_models
from agents.prompts import QUALITY_JUDGE_PROMPT
from api.dependencies import _price_rank
from api.tracing import capture_spans, get_tracer
from evals.benchmark.common import has_provider_key
from evals.benchmark.judge import render_evidence
from evals.benchmark.metrics import ROOT_SPAN_NAME, SPAN_ATTRIBUTE_CAP, extract_metrics
from tests.conftest import _eval_model, models_where, one_per_provider


class QualityScores(BaseModel):
    """Structured scoring model for LLM-as-judge evaluation."""

    relevance: int = Field(
        description="1-5: How relevant is the response to the query?"
    )
    accuracy: int = Field(
        description="1-5: Do the figures agree with the tool outputs and the filing checks?"
    )
    completeness: int = Field(
        description="1-5: How completely does the response address all parts of the query?"
    )
    reasoning: str = Field(
        description="Brief explanation of the scores"
    )


# ── Judge model ──────────────────────────────────────────────────────────────


def pick_judge_model(
    under_test: ModelDef,
    models: list[ModelDef],
    has_key: Callable[[ModelDef], bool],
) -> ModelDef | None:
    """The registry model that judges answers written by `under_test`.

    Never `under_test` itself. Prefers a model of another provider (a
    different vendor shares no habits with the model it grades), then another
    model of the same provider. Among equals the cheapest wins, as for the
    model under test, then the id. None when no other model has a key.
    """
    others = [m for m in models if m.id != under_test.id and has_key(m)]
    others.sort(key=lambda m: (m.provider == under_test.provider, _price_rank(m), m.id))
    return others[0] if others else None


@pytest.fixture(scope="session")
def judge_llm(llm):
    """The judge's chat model: a registry model other than the one under test
    (`llm`, which honours EVAL_MODEL_ID). Skips when no second model has a key."""
    from unittest.mock import patch

    import langchain.chat_models
    from evals.benchmark.judge import build_judge_llm

    under_test = _eval_model()
    judge = pick_judge_model(under_test, get_all_models(), has_provider_key)
    if judge is None:
        pytest.skip(
            f"no provider key set for a registry model other than {under_test.id!r} to judge with"
        )
    # Same call limits as the `llm` fixture: provider clients default to no timeout.
    bounded_init = partial(langchain.chat_models.init_chat_model, timeout=60, max_retries=1)
    with patch("langchain.chat_models.init_chat_model", bounded_init):
        return build_judge_llm(judge)


# ── What the judge is shown ──────────────────────────────────────────────────

_NO_CHECKS = (
    "No dollar figure in the response could be matched to a line of the company's "
    "income, balance sheet or cash-flow statement. That is not evidence of an error."
)


def render_figure_checks(checks: list[dict]) -> str:
    """The figure checker's verdicts as prompt text, one line per figure."""
    if not checks:
        return _NO_CHECKS
    lines = []
    for c in checks:
        where = f"{c['label']}, {c['fiscal_period']}, {c['form']} {c['accession']}"
        if c["status"] == "verified":
            lines.append(f"VERIFIED: {c['text']} matches {where} (filing value {c['filing_value']:,.2f}).")
        else:
            lines.append(
                f"MISMATCH: {c['text']} is given for {where}, but the filing reports {c['filing_value']:,.2f}."
            )
    return "\n".join(lines)


@dataclass
class Answer:
    response: str
    figure_checks: list[dict]
    evidence: str  # the tool calls the agent made, rendered for the judge


async def ask(agent, query: str) -> Answer:
    """Run `query` through `agent`, recording the tool outputs it used.

    Tool outputs come from the same spans the benchmark's evidence does
    (`extract_metrics`), run under a root span like a benchmark question.
    """
    with capture_spans(max_attribute_length=SPAN_ATTRIBUTE_CAP) as captured:
        with get_tracer().start_as_current_span(ROOT_SPAN_NAME):
            result = await agent.invoke({"messages": [HumanMessage(content=query)]})
    evidence = render_evidence(extract_metrics(captured.spans).evidence).text
    return Answer(result["messages"][-1].content, result.get("figure_checks") or [], evidence)


def judge_prompt(query: str, answer: Answer) -> str:
    return QUALITY_JUDGE_PROMPT.format(
        query=query,
        response=answer.response,
        evidence=answer.evidence,
        figure_checks=render_figure_checks(answer.figure_checks),
    )


def _judge_response(judge: Any, query: str, answer: Answer) -> QualityScores:
    """Ask the judge LLM to score an agent response.

    Uses structured_llm (with_structured_output; native JSON-schema mode for
    Claude) to get a QualityScores Pydantic model back, just like the planner
    uses it for QueryClassification and QueryPlan.
    """
    from agents.llm_factory import structured_llm

    return structured_llm(judge, QualityScores).invoke(judge_prompt(query, answer))


@pytest.mark.eval_quality
class TestResponseQuality:
    """LLM-as-judge scoring for agent responses."""

    async def test_simple_query_quality(self, agent, judge_llm):
        """Simple stock info query should score >= 3 on relevance and accuracy."""
        query = "What is Apple's current stock price and P/E ratio?"
        answer = await ask(agent, query)

        scores = _judge_response(judge_llm, query, answer)

        assert scores.relevance >= 3, (
            f"Relevance {scores.relevance}/5 too low. {scores.reasoning}"
        )
        assert scores.accuracy >= 3, (
            f"Accuracy {scores.accuracy}/5 too low. {scores.reasoning}"
        )

    async def test_complex_query_quality(self, agent, judge_llm):
        """Complex multi-source query: relevant, complete, and no filing figure contradicted.

        The SEC-filing figures in the answer are checked against the XBRL
        statements (no LLM); a mismatch is a wrong figure, whatever the judge says.
        """
        query = "Analyze Apple's risk factors and financial health from their SEC filings"
        answer = await ask(agent, query)

        mismatches = [c for c in answer.figure_checks if c["status"] == "mismatch"]
        assert not mismatches, "figures contradict the filing: " + render_figure_checks(mismatches)

        scores = _judge_response(judge_llm, query, answer)

        assert scores.relevance >= 3, (
            f"Relevance {scores.relevance}/5 too low. {scores.reasoning}"
        )
        assert scores.completeness >= 3, (
            f"Completeness {scores.completeness}/5 too low. {scores.reasoning}"
        )

    async def test_golden_query_key_terms(self, agent, llm, golden_queries):
        """Golden queries should mention all must_mention terms in response.

        This is a hard content check — the must_mention terms are fundamental
        to a correct response (e.g., a technical analysis MUST mention RSI).
        We use case-insensitive matching.
        """
        for case in golden_queries:
            result = await agent.invoke({
                "messages": [HumanMessage(content=case["query"])]
            })
            response = result["messages"][-1].content.lower()

            for term in case["must_mention"]:
                assert term.lower() in response, (
                    f"Golden query '{case['id']}': response missing '{term}'. "
                    f"First 300 chars: {response[:300]}"
                )


# ── Keyless unit tests of the helpers (no marker: they run in the default suite) ──


def _all_keys(_model: ModelDef) -> bool:
    return True


class TestPickJudgeModel:
    def test_never_the_model_under_test(self):
        for under_test in get_all_models():
            judge = pick_judge_model(under_test, get_all_models(), _all_keys)
            assert judge is None or judge.id != under_test.id

    def test_prefers_another_provider(self):
        firsts = one_per_provider()
        if len(firsts) < 2:
            pytest.skip("the registry has models of one provider only")

        judge = pick_judge_model(firsts[0], get_all_models(), _all_keys)

        assert judge.provider != firsts[0].provider

    def test_takes_the_cheapest_model_of_another_provider(self):
        first, *_ = one_per_provider()
        foreign = [m for m in get_all_models() if m.provider != first.provider]
        if not foreign:
            pytest.skip("the registry has models of one provider only")

        judge = pick_judge_model(first, get_all_models(), _all_keys)

        assert judge == min(foreign, key=lambda m: (_price_rank(m), m.id))

    def test_falls_back_to_another_model_of_the_same_provider(self):
        same = max((models_where(provider=m.provider) for m in one_per_provider()), key=len)
        if len(same) < 2:
            pytest.skip("no provider has two registry models")
        keyed = {m.id for m in same}

        judge = pick_judge_model(same[0], get_all_models(), lambda m: m.id in keyed)

        assert judge.provider == same[0].provider and judge.id != same[0].id

    def test_none_when_only_the_model_under_test_has_a_key(self):
        under_test = get_all_models()[0]

        assert pick_judge_model(under_test, get_all_models(), lambda m: m.id == under_test.id) is None

    def test_ignores_models_without_a_key(self):
        under_test, keyed = get_all_models()[0], get_all_models()[-1]
        if keyed.id == under_test.id:
            pytest.skip("the registry has one model")

        assert pick_judge_model(under_test, get_all_models(), lambda m: m.id == keyed.id) == keyed


CHECKS = [
    {"text": "$420.0 billion", "start": 0, "end": 14, "status": "verified", "concept": "us-gaap_Revenues",
     "label": "Net sales", "fiscal_period": "FY2025", "filing_value": 420e9, "form": "10-K",
     "accession": "0000320193-25-000101"},
    {"text": "$110.0 billion", "start": 20, "end": 34, "status": "mismatch", "concept": "us-gaap_NetIncomeLoss",
     "label": "Net income", "fiscal_period": "FY2025", "filing_value": 102e9, "form": "10-K",
     "accession": "0000320193-25-000101"},
]


class TestJudgePrompt:
    def test_figure_checks_list_each_verdict_with_the_filing_value(self):
        text = render_figure_checks(CHECKS)

        assert "VERIFIED: $420.0 billion matches Net sales, FY2025, 10-K 0000320193-25-000101" in text
        assert (
            "MISMATCH: $110.0 billion is given for Net income, FY2025, 10-K 0000320193-25-000101, "
            "but the filing reports 102,000,000,000.00" in text
        )

    def test_no_checks_is_stated_not_left_blank(self):
        assert "could be matched" in render_figure_checks([])

    def test_prompt_carries_the_query_response_tool_outputs_and_checks(self):
        answer = Answer(
            response="Net sales were $420.0 billion.",
            figure_checks=CHECKS,
            evidence="[1] tool: get_income_statement\ninput: \noutput:\nNet sales | 420000000000",
        )

        prompt = judge_prompt("How did it do?", answer)

        assert "Query: How did it do?" in prompt
        assert "Net sales were $420.0 billion." in prompt
        assert "[1] tool: get_income_statement" in prompt and "420000000000" in prompt
        assert "MISMATCH: $110.0 billion" in prompt
        assert "cannot verify" not in prompt

    def test_the_judge_is_told_to_score_accuracy_against_the_data(self):
        prompt = judge_prompt("q", Answer("r", [], "e"))

        assert "figure checks" in prompt.lower() and "tool outputs" in prompt.lower()
        assert "Do NOT mark a figure wrong because it differs from what you remember" in prompt


class TestAsk:
    """`ask` runs the real PlanningAgent (scripted chat model at the LLM boundary,
    in-memory EDGAR behind the tools) and returns what the judge is shown."""

    async def test_collects_the_tool_outputs_and_figure_checks(self, monkeypatch):
        from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

        from agents.graph.analyst_graph import PlanningAgent, create_planning_workflow
        from tests.sec_fakes import FakeEdgar, tenk, tenq

        class Scripted(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        edgar = FakeEdgar()
        edgar.publish(tenk("0000320193-25-000101", "2025-11-01", "risk", conditional=True))
        edgar.publish(tenq("0000320193-26-000111", "2026-08-01", "risk", statements=True))
        edgar.install(monkeypatch)
        llm = Scripted(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "QueryClassification", "id": "c0",
                "args": {"complexity": "simple", "reasoning": "one lookup", "estimated_tools": 1},
            }]),
            AIMessage(content="", tool_calls=[{"name": "get_income_statement", "args": {}, "id": "c1"}]),
            AIMessage(content="In fiscal 2025, net sales were $420.0 billion and net income was $110.0 billion."),
        ])
        agent = PlanningAgent(create_planning_workflow(llm, "TSTC"), "TSTC")

        answer = await ask(agent, "How did TESTCO do in fiscal 2025?")

        assert answer.response.startswith("In fiscal 2025, net sales were $420.0 billion")
        assert "tool: get_income_statement" in answer.evidence
        assert "Net sales" in answer.evidence
        assert [(c["text"], c["status"]) for c in answer.figure_checks] == [
            ("$420.0 billion", "verified"), ("$110.0 billion", "mismatch"),
        ]
        assert "MISMATCH: $110.0 billion" in judge_prompt("q", answer)
