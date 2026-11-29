"""
LangGraph workflow for financial analysis with query planning.

Architecture:
- Simple queries → ReAct agent directly
- Complex queries → Planner → Step Executor → Synthesizer

Streaming:
- stream() yields events as the graph executes (node transitions,
  tool calls, thinking blocks, tokens, final response)
- invoke() runs the graph to completion and returns only the final response
"""

import asyncio
import contextlib
import json
import logging
import os
import threading
from collections import Counter
from typing import Dict, Any, TypedDict, Annotated, Optional, List, Literal, Generator, Union, Awaitable, Callable, AsyncIterator
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from pydantic import BaseModel, ValidationError
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langgraph.types import Send

from agents.llm_utils import extract_text, parse_llm_response
from agents.prompts import (
    SEC_AGENT_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
)
from agents.planner import (
    QueryPlanner,
    QueryPlan,
    QueryClassification,
    AnalysisStep,
    create_planner,
)
from agents.sec_workflow import analysis_cache
from agents.sec_workflow.statement_facts import StatementFact, filing_facts
from agents.verification import check_figures, company_names, has_candidates
from api.llm_concurrency import llm_slot

logger = logging.getLogger(__name__)

# Wall-clock ceiling per LLM call. Gemini 3 with thinking enabled can hang
# indefinitely on adversarial prompts; without a timeout the WS session pins
# an agent in memory and the user sees nothing. Env-overridable.
LLM_CALL_TIMEOUT = float(os.getenv("LLM_CALL_TIMEOUT_SECONDS", "120"))

# Streaming calls apply LLM_CALL_TIMEOUT as an *idle* deadline (time to first
# chunk / between chunks) so a slow-but-progressing synthesis isn't killed
# mid-answer. This hard cap still bounds the total so a trickling stream can't
# pin the WS session forever. Env-overridable.
LLM_STREAM_MAX_SECONDS = float(os.getenv("LLM_STREAM_MAX_SECONDS", "300"))

# Cap on conversation history passed to the ReAct agent. Bounds per-turn token
# cost; without this, every prior message is re-sent to the LLM each turn so
# multi-turn sessions compound their input tokens. The current user message is
# always preserved (it's the last in `messages`).
MESSAGES_HISTORY_LIMIT = int(os.getenv("MESSAGES_HISTORY_LIMIT", "30"))

# Ceiling on loading a company's XBRL facts to check an answer's figures
# (an EDGAR fetch on first use). Past it the answer goes out unchecked. The
# chat socket takes the next query only once the check is done.
FIGURE_CHECK_TIMEOUT = float(os.getenv("FIGURE_CHECK_TIMEOUT_SECONDS", "5"))


def _truncate_messages(messages: List[BaseMessage], limit: int = MESSAGES_HISTORY_LIMIT) -> List[BaseMessage]:
    """Return at most `limit` most-recent messages without mutating the input."""
    if len(messages) <= limit:
        return messages
    return messages[-limit:]


class LLMTimeoutError(RuntimeError):
    """Raised when an LLM call exceeds `LLM_CALL_TIMEOUT`."""

    pass


async def _run_with_timeout(coro, *, label: str):
    """Wrap an LLM coroutine in a process-wide concurrency slot + timeout.

    Acquires the LLM dispatch slot first (with its own short wait timeout)
    so a saturated queue fails fast rather than burning the 120s LLM
    timeout while idle. Surfaces timeouts as a typed error the streaming
    layer renders as `{"type": "error", ...}`.
    """
    async with llm_slot():
        try:
            return await asyncio.wait_for(coro, timeout=LLM_CALL_TIMEOUT)
        except asyncio.TimeoutError as e:
            logger.warning("LLM call timed out: label=%s timeout=%ss", label, LLM_CALL_TIMEOUT)
            raise LLMTimeoutError(f"LLM call '{label}' timed out after {LLM_CALL_TIMEOUT}s") from e


async def _stream_with_timeout(
    chunks: AsyncIterator[Any], on_chunk: Callable[[Any], None], *, label: str
) -> None:
    """Consume an LLM stream under an idle deadline plus a total cap.

    Each chunk must arrive within `LLM_CALL_TIMEOUT` of the previous one (or of
    the start), and the whole stream must finish within `LLM_STREAM_MAX_SECONDS`.
    Holds one LLM dispatch slot for the stream's lifetime, like `_run_with_timeout`.
    """
    loop = asyncio.get_running_loop()
    async with llm_slot():
        it = chunks.__aiter__()
        deadline = loop.time() + LLM_STREAM_MAX_SECONDS
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise LLMTimeoutError(
                        f"LLM call '{label}' exceeded the {LLM_STREAM_MAX_SECONDS}s stream cap"
                    )
                idle = min(LLM_CALL_TIMEOUT, remaining)
                try:
                    chunk = await asyncio.wait_for(anext(it), timeout=idle)
                except StopAsyncIteration:
                    return
                except asyncio.TimeoutError as e:
                    logger.warning("LLM stream stalled: label=%s idle_timeout=%ss", label, idle)
                    raise LLMTimeoutError(
                        f"LLM call '{label}' produced no output for {idle:.0f}s"
                    ) from e
                on_chunk(chunk)
        finally:
            aclose = getattr(it, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()


class StepResult(TypedDict):
    """Typed record for a single executed plan step.

    `data` is the parsed JSON payload from a structured tool (e.g. the SEC
    LLM-analysis tools, which dump Pydantic models as JSON). For tools that
    return prose, `data` is empty and `raw` carries the string. `filing_ref`
    is extracted from `data.filing_metadata` so downstream nodes (the
    reconciler) can group results by the filing they describe.
    """

    tool: str
    data: Dict[str, Any]
    raw: str
    filing_ref: Optional[str]
    error: Optional[str]


def merge_step_results(
    left: Dict[int, StepResult], right: Dict[int, StepResult]
) -> Dict[int, StepResult]:
    """Reducer for `step_results` — concurrent workers each write a unique step_id.

    Keys are unique by construction (one step_id per worker), so dict union is
    commutative and associative — the requirements LangGraph imposes on
    reducers for parallel writes.
    """
    return {**left, **right}


def _extract_filing_ref(data: Dict[str, Any]) -> Optional[str]:
    """Pull a stable filing identifier out of a tool's structured payload.

    Priority: accession_number > form_type:filing_date > filing_date > None.
    Tools that don't include `filing_metadata` (stock, market, briefing) return
    None and are skipped by the reconciler.
    """
    metadata = data.get("filing_metadata") if isinstance(data, dict) else None
    if not isinstance(metadata, dict):
        return None

    accession = metadata.get("accession_number")
    if accession:
        return str(accession)

    form_type = metadata.get("form_type")
    filing_date = metadata.get("filing_date")
    if form_type and filing_date:
        return f"{form_type}:{filing_date}"
    if filing_date:
        return str(filing_date)
    return None


class Conflict(TypedDict):
    """A cross-tool disagreement on a structured field for the same filing.

    Surfaced by the reconciler when two or more workers describe the same
    `filing_ref` but report different values for a structured field
    (e.g. `event_type`). The synthesizer is instructed to address conflicts
    explicitly rather than emitting two contradictory descriptions.
    """

    filing_ref: str
    step_ids: List[int]
    field: str
    values: List[Any]


class AnalysisState(TypedDict):
    """Unified state for the analysis workflow."""

    # Core
    messages: Annotated[List[BaseMessage], add_messages]
    ticker: str

    # Planning
    query_complexity: str  # simple | moderate | complex
    classification: Optional[QueryClassification]
    plan: Optional[QueryPlan]

    # Execution
    step_results: Annotated[Dict[int, StepResult], merge_step_results]
    conflicts: List[Conflict]

    # Output
    final_response: str
    figure_checks: List[dict]  # FigureCheck.to_json() per checked figure


def _get_latest_query(messages: List[BaseMessage]) -> str:
    """Extract the latest user query from messages."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


def _create_tools(
    ticker: str,
    llm: BaseChatModel,
    tavily_api_key: Optional[str] = None,
    user_id: str | None = None,
    search_budget: Optional[Callable[[], Awaitable[bool]]] = None,
):
    """Create all available tools for the ticker."""
    from agents.tools.sec_tools import create_sec_tools
    from agents.tools.stock_tools import create_stock_tools
    from agents.tools.market_tools import create_market_tools

    tools = create_sec_tools(ticker, llm)
    tools.extend(create_stock_tools(ticker))
    tools.extend(create_market_tools())

    if tavily_api_key:
        from agents.tools.research_tools import create_research_tools

        research_tools = create_research_tools(ticker, tavily_api_key, search_budget)
        tools.extend(research_tools)

    # Briefing history tools (always available — returns "no history" if DB is empty)
    from agents.tools.briefing_tools import create_briefing_tools
    tools.extend(create_briefing_tools(ticker, user_id=user_id))

    return tools


def _build_tools_dict(tools: List[Any]) -> Dict[str, Any]:
    """Convert tools list to name->Tool dict for traced execution.

    Mapping to the Tool object (not ``tool.func``) lets the worker call
    ``await tool.ainvoke(...)`` with the step's planned arguments (see
    ``_step_tool_input``), which propagates LangChain's tracing contextvars.
    Calling ``tool.func()`` directly bypasses tracing, so per-tool LLM runs
    appear as orphan ``RunnableSequence`` spans in LangSmith and the parent
    chat trace under-counts cost by 5-15x.
    """
    return {tool.name: tool for tool in tools}


# =============================================================================
# Node Functions
# =============================================================================


UNCLEAR_QUERY_RESPONSE = (
    "I couldn't understand that message. Could you rephrase your question? "
    "For example, you can ask about stock price, financials, risk factors, "
    "technical indicators, or recent SEC filings."
)


def create_router_node(planner: QueryPlanner):
    """Create router node that classifies query complexity."""

    async def router(state: AnalysisState) -> AnalysisState:
        query = _get_latest_query(state["messages"])

        if not query:
            state["query_complexity"] = "simple"
            state["classification"] = None
            return state

        classification = await _run_with_timeout(
            asyncio.to_thread(planner.classify_query, query),
            label="classify_query",
        )
        state["classification"] = classification

        # Unclear queries get a clarification response — no tools invoked
        if classification.complexity == "unclear":
            state["query_complexity"] = "unclear"
            state["final_response"] = UNCLEAR_QUERY_RESPONSE
            return state

        # Determine complexity routing
        if classification.complexity == "simple" and classification.estimated_tools <= 1:
            state["query_complexity"] = "simple"
        else:
            state["query_complexity"] = "complex"

        return state

    return router


def create_react_node(react_agent: Any):
    """Create node that runs the ReAct agent for simple queries."""

    async def react_node(state: AnalysisState) -> AnalysisState:
        # Truncate history before passing to the LLM so multi-turn sessions
        # don't compound input-token cost.
        bounded_messages = _truncate_messages(state["messages"])

        result = await _run_with_timeout(
            react_agent.ainvoke({"messages": bounded_messages}),
            label="react_agent",
        )

        if result and "messages" in result:
            response = extract_text(result["messages"][-1].content)
        else:
            response = str(result)

        state["final_response"] = response
        return state

    return react_node


# Failures that cost only the plan: the query is still answerable on the ReAct
# path. Budget and concurrency refusals are deliberately absent — retrying
# them on another LLM path would bypass the refusal.
_PLANNING_FAILURES = (LLMTimeoutError, OutputParserException, ValidationError)


def create_planner_node(planner: QueryPlanner):
    """Create node that generates an execution plan for complex queries.

    If planning fails (unparseable or invalid plan, timeout, or no plan at
    all), the query is downgraded to "simple" and `dispatch_steps` routes it
    to the ReAct agent instead of failing the turn.
    """

    async def planner_node(state: AnalysisState) -> AnalysisState:
        query = _get_latest_query(state["messages"])

        try:
            plan = await _run_with_timeout(
                asyncio.to_thread(planner.create_plan, query),
                label="create_plan",
            )
            if plan is None:
                logger.warning("Planner returned no plan, answering with the ReAct agent")
        except _PLANNING_FAILURES as e:
            logger.warning("Planning failed, answering with the ReAct agent: %s: %s", type(e).__name__, e)
            plan = None

        if plan is None:
            state["query_complexity"] = "simple"
        state["plan"] = plan
        state["step_results"] = {}

        return state

    return planner_node


def _build_step_result(
    tool_name: str,
    raw: str,
    error: Optional[str] = None,
) -> StepResult:
    """Wrap a tool's raw output as a typed StepResult.

    Tries to parse `raw` as JSON; if it isn't structured, `data` stays empty
    and downstream nodes fall back to the raw string. `filing_ref` is pulled
    from `data.filing_metadata` so the reconciler can group results across
    tools that hit the same filing.
    """
    data: Dict[str, Any] = {}
    if not error:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
        except (json.JSONDecodeError, TypeError):
            pass

    return StepResult(
        tool=tool_name,
        data=data,
        raw=raw,
        filing_ref=_extract_filing_ref(data),
        error=error,
    )


def _step_tool_input(tool: Any, step: AnalysisStep, user_query: str) -> Union[Dict[str, Any], str]:
    """The input the worker passes to a planned step's tool.

    The step's planned `args` are validated through the tool's args schema,
    which maps aliases (`topic` -> `query`) and drops unknown names. A planned
    value the schema rejects costs only the arguments, not the step: the tool
    runs with its schema defaults instead. Fallback rule: a tool with a
    `query` argument that the plan left blank searches the user's question
    instead of nothing. Other blank arguments take the schema's default (e.g.
    `get_8k_item` -> Item 2.02). A tool without a Pydantic args schema (a
    single-input `Tool`) gets the empty string.
    """
    schema = getattr(tool, "args_schema", None)
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        return ""
    try:
        args = schema.model_validate(step.args_dict()).model_dump()
    except ValidationError as e:
        logger.warning(
            "Step %s: args %s don't fit tool %s, running it with its defaults: %s",
            step.id, step.args_dict(), step.tool, e,
        )
        args = schema.model_validate({}).model_dump()
    if "query" in args and not str(args["query"]).strip():
        args["query"] = user_query
    return args


def create_worker_node(tools_dict: Dict[str, Any]):
    """Create the per-step worker node fanned out via Send.

    The worker receives a Send payload `{"step": AnalysisStep, "query": str}`
    (the user's question) and runs the tool referenced by that step with the
    step's planned arguments (see `_step_tool_input`). It returns
    `{"step_results": {step_id: ...}}`, which `merge_step_results` unions into
    the parent state.

    Async dispatch: the worker is `async def` and calls `tool.ainvoke(...)`.
    Every tool is a `StructuredTool`. The SEC, research and briefing tools
    are async-only (`coroutine=`, no sync `func`) and run on the event loop;
    the sync stock and market tools (`func=`) are bridged to a thread pool by
    `ainvoke`.

    Tracing context (LangChain run ids) is propagated automatically by
    LangGraph's runtime across Send invocations — no manual `contextvars`
    handling needed, unlike the previous ThreadPoolExecutor implementation.
    """

    async def worker(payload: Dict[str, Any]) -> Dict[str, Any]:
        step: AnalysisStep = payload["step"]

        if step.tool not in tools_dict:
            msg = f"Tool '{step.tool}' not found"
            result = _build_step_result(step.tool, f"[ERROR: {msg}]", error=msg)
        else:
            tool = tools_dict[step.tool]
            try:
                tool_input = _step_tool_input(tool, step, payload.get("query", ""))
                raw = str(await tool.ainvoke(tool_input))
                result = _build_step_result(step.tool, raw)
            except Exception as e:
                msg = str(e)
                result = _build_step_result(step.tool, f"[ERROR: {msg}]", error=msg)

        return {"step_results": {step.id: result}}

    return worker


def dispatch_steps(state: AnalysisState) -> Union[List[Send], List[str]]:
    """Conditional edge from `planner`: fan out one Send per plan step.

    `depends_on` is intentionally ignored — every step runs in parallel in a
    single LangGraph superstep. The planner emits independent steps in
    practice; ordering is a follow-up if a real query surfaces it.

    If planning failed, the planner node downgraded the query to "simple":
    answer it with the ReAct agent. If the plan is otherwise missing or empty,
    route directly to the synthesizer so the graph terminates cleanly instead
    of waiting for workers that never fire.

    Each Send also carries the user's question, the worker's fallback search
    query for a step whose plan left `query` blank.
    """
    if state.get("query_complexity") == "simple":
        return ["react_agent"]
    plan = state.get("plan")
    if not plan or not plan.steps:
        return ["synthesizer"]
    query = _get_latest_query(state.get("messages") or [])
    return [Send("worker", {"step": step, "query": query}) for step in plan.steps]


# Structured fields the reconciler compares across step_results sharing a
# filing_ref. `event_type` is the canonical case (the GOOGL bug shape from
# #30); add new fields here when other cross-tool conflicts surface.
RECONCILABLE_FIELDS = ("event_type",)


def create_reconciler_node():
    """Create the reconciler node: groups step_results by filing_ref and flags
    structured-field disagreements between tools that hit the same filing.

    Pure Python — no LLM. The synthesizer consumes the resulting `conflicts`
    list and is prompted to surface them explicitly. This moves cross-tool
    deduplication out of prose-judgement and into deterministic code.
    """

    def reconciler(state: AnalysisState) -> Dict[str, Any]:
        groups: Dict[str, List[tuple[int, StepResult]]] = {}
        for step_id, result in (state.get("step_results") or {}).items():
            ref = result.get("filing_ref") if isinstance(result, dict) else None
            if not ref:
                continue
            groups.setdefault(ref, []).append((step_id, result))

        conflicts: List[Conflict] = []
        for ref, items in groups.items():
            if len(items) < 2:
                continue
            for field in RECONCILABLE_FIELDS:
                values = []
                step_ids = []
                seen: set = set()
                for step_id, result in items:
                    val = result.get("data", {}).get(field)
                    if val is None:
                        continue
                    step_ids.append(step_id)
                    if val not in seen:
                        seen.add(val)
                        values.append(val)
                if len(values) > 1:
                    conflicts.append(
                        Conflict(
                            filing_ref=ref,
                            step_ids=sorted(step_ids),
                            field=field,
                            values=values,
                        )
                    )

        return {"conflicts": conflicts}

    return reconciler


def _format_step_result_for_prompt(result: StepResult) -> str:
    """Render a StepResult for the synthesizer.

    Prefer the structured `data` payload (full Pydantic dump from the SEC
    analysis tools) so the synthesizer sees every field. Fall back to `raw`
    for prose-returning tools (stock, market, briefing) and error markers.
    """
    if result.get("data"):
        return json.dumps(result["data"], indent=2, default=str)
    return result.get("raw", "[No result]")


def _format_conflicts_for_prompt(conflicts: List[Conflict]) -> str:
    """Render the reconciler's conflict list as a CONFLICTS DETECTED block.

    Empty when no conflicts — the synthesizer prompt absorbs the empty string
    cleanly so the existing input_variables list doesn't change.
    """
    if not conflicts:
        return ""

    lines = ["", "=== CONFLICTS DETECTED ==="]
    for c in conflicts:
        lines.append(
            f"Filing {c['filing_ref']} (steps {c['step_ids']}): "
            f"{c['field']} disagreement — {c['values']}"
        )
    return "\n".join(lines) + "\n"


def _build_synthesis_prompt(state: AnalysisState, ticker: str) -> str:
    """Build the synthesis prompt from plan state. Shared by streaming and non-streaming paths."""
    plan = state["plan"]
    step_results = state["step_results"]
    conflicts = state.get("conflicts") or []
    query = _get_latest_query(state["messages"])

    results_text = []
    if plan:
        for step in plan.steps:
            result = step_results.get(step.id)
            rendered = (
                _format_step_result_for_prompt(result) if result else "[No result]"
            )
            results_text.append(
                f"=== Step {step.id}: {step.action} (via {step.tool}) ===\n{rendered}\n"
            )

    synthesis_approach = plan.synthesis_approach if plan else "Combine findings into a comprehensive answer"

    return SYNTHESIS_SYSTEM_PROMPT.format(
        ticker=ticker,
        step_results="\n".join(results_text) + _format_conflicts_for_prompt(conflicts),
        query=query,
        synthesis_approach=synthesis_approach,
    )


def _process_streaming_chunk(chunk, writer) -> str:
    """Process a single LLM streaming chunk, emitting events via writer.

    Uses parse_llm_response from llm_utils for consistent parsing,
    then emits thinking/token events via the stream writer.

    Returns the text content extracted from this chunk (for accumulation).
    """
    parsed = parse_llm_response(chunk)

    if parsed.thinking:
        writer({"type": "thinking", "message": parsed.thinking})
    if parsed.text:
        writer({"type": "token", "message": parsed.text})

    return parsed.text


def create_synthesizer_node(llm: BaseChatModel, ticker: str):
    """Create node that synthesizes all step results into final response.

    Supports two execution modes:
    - Streaming (via workflow.stream): uses get_stream_writer() to emit
      thinking blocks and tokens in real-time as the LLM generates them.
    - Non-streaming (via workflow.invoke): falls back to llm.invoke() for
      the complete response at once. This keeps backward compatibility.
    """

    async def synthesizer(state: AnalysisState) -> AnalysisState:
        prompt = _build_synthesis_prompt(state, ticker)

        # Try to get a stream writer — only available inside workflow.stream()
        writer = None
        try:
            from langgraph.config import get_stream_writer

            writer = get_stream_writer()
        except Exception:
            pass

        if writer:
            # Streaming path: emit tokens/thinking as they arrive. Times out on
            # stalls (no chunk within LLM_CALL_TIMEOUT), not on total length;
            # LLM_STREAM_MAX_SECONDS caps the whole stream.
            parts: List[str] = []
            await _stream_with_timeout(
                llm.astream(prompt),
                lambda chunk: parts.append(_process_streaming_chunk(chunk, writer)),
                label="synthesizer_stream",
            )
            state["final_response"] = "".join(parts)
        else:
            response = await _run_with_timeout(
                llm.ainvoke(prompt), label="synthesizer_invoke"
            )
            state["final_response"] = extract_text(response.content)

        return state

    return synthesizer


# Per ticker: figure-check fact loads still running after their check timed
# out. A worker thread can't be cancelled, so a later check of the ticker is
# skipped instead of stacking another load (and its EDGAR locks) behind it.
# Threading primitives: loads finish on worker threads, and the API may run
# more than one event loop.
_stalled_loads: Counter[str] = Counter()
_stalled_lock = threading.Lock()


class _FactsLoad:
    """One worker-thread load of a ticker's statement facts and the names
    that mean the company (``company_names``)."""

    def __init__(self, ticker: str):
        self.ticker = ticker
        self.key = ticker.upper()
        self.done = False
        self.stalled = False

    def run(self) -> tuple[list[StatementFact], tuple[str, ...]]:
        try:
            facts = filing_facts(self.ticker)
            if not facts:
                return facts, ()
            # filing_facts loaded the company (the shared retriever), so its
            # name costs no EDGAR request.
            name = analysis_cache.get_retriever(self.ticker).company.name
            return facts, company_names(self.ticker, name)
        finally:
            with _stalled_lock:
                self.done = True
                if self.stalled:
                    _stalled_loads[self.key] -= 1
                    if _stalled_loads[self.key] <= 0:
                        del _stalled_loads[self.key]

    def stall(self) -> None:
        """Its check gave up waiting: until it finishes, checks of the ticker skip."""
        with _stalled_lock:
            if not self.done:
                self.stalled = True
                _stalled_loads[self.key] += 1


def create_verifier_node():
    """Create the verifier node: checks the answer's dollar figures against
    the company's XBRL face statements (``check_figures``). No LLM.

    Facts are loaded only when the answer has a figure to check, under
    ``FIGURE_CHECK_TIMEOUT``, and not while an earlier timed-out load of the
    ticker is still running. Any failure leaves the answer unchecked
    (``figure_checks`` empty) rather than failing the turn.
    """

    async def verifier(state: AnalysisState) -> Dict[str, Any]:
        # Offsets must index the exact string stream() sends as the response.
        text = extract_text(state.get("final_response") or "")
        if not has_candidates(text):
            return {"figure_checks": []}
        ticker = state["ticker"]
        load = _FactsLoad(ticker)
        with _stalled_lock:
            stalled = _stalled_loads[load.key] > 0
        if stalled:
            logger.info("[%s] figure check skipped: an earlier facts load is still running", ticker)
            return {"figure_checks": []}
        try:
            facts, names = await asyncio.wait_for(
                asyncio.to_thread(load.run), timeout=FIGURE_CHECK_TIMEOUT
            )
            checks = check_figures(text, facts, entity_names=names)
        except Exception as e:
            if isinstance(e, TimeoutError):
                load.stall()
            logger.warning("[%s] figure check skipped: %s: %s", ticker, type(e).__name__, e)
            return {"figure_checks": []}
        return {"figure_checks": [check.to_json() for check in checks]}

    return verifier


# =============================================================================
# Routing Functions
# =============================================================================


def route_by_complexity(state: AnalysisState) -> Literal["react_agent", "planner", "__end__"]:
    """Route based on query complexity.

    Returns "__end__" for unclear queries — the router already set
    final_response, so no further processing is needed.
    """
    if state["query_complexity"] == "unclear":
        return END
    if state["query_complexity"] == "simple":
        return "react_agent"
    return "planner"


# =============================================================================
# Graph Construction
# =============================================================================


def create_planning_workflow(
    llm: BaseChatModel,
    ticker: str,
    tavily_api_key: Optional[str] = None,
    synthesizer_llm: Optional[BaseChatModel] = None,
    user_id: str | None = None,
    search_budget: Optional[Callable[[], Awaitable[bool]]] = None,
    tools: Optional[List[Any]] = None,
) -> StateGraph:
    """
    Create the unified LangGraph workflow with planning capabilities.

    ``tools`` defaults to ``_create_tools`` for this ticker; callers that need
    the list too (``create_planning_agent`` counts it) build it and pass it in.

    Flow:
    1. Router classifies query complexity
    2. Simple → ReAct agent → Verifier → END
    3. Complex → Planner → dispatch_steps (Send fan-out) → Worker (×N) → Reconciler → Synthesizer → Verifier → END

    Args:
        llm: Main LLM for router, planner, react agent (must NOT have thinking
             enabled — Gemini's thought signatures conflict with tool calls)
        ticker: Company ticker symbol
        tavily_api_key: Optional Tavily key for research tools
        synthesizer_llm: Optional separate LLM for the synthesizer node.
             This can have thinking enabled since it doesn't call tools.
             Falls back to `llm` if not provided.
    """
    # Create tools and planner
    if tools is None:
        tools = _create_tools(ticker, llm, tavily_api_key, user_id=user_id, search_budget=search_budget)
    tools_dict = _build_tools_dict(tools)
    has_research = tavily_api_key is not None

    planner = create_planner(llm, ticker, has_research, tools=tools)

    # Create ReAct agent for simple queries
    system_prompt = SEC_AGENT_SYSTEM_PROMPT.format(ticker=ticker)
    react_agent = create_react_agent(llm, tools, prompt=system_prompt)

    # Build the graph
    workflow = StateGraph(AnalysisState)

    # Add nodes — synthesizer gets its own LLM (optionally with thinking)
    workflow.add_node("router", create_router_node(planner))
    workflow.add_node("react_agent", create_react_node(react_agent))
    workflow.add_node("planner", create_planner_node(planner))
    workflow.add_node("worker", create_worker_node(tools_dict))
    workflow.add_node("reconciler", create_reconciler_node())
    workflow.add_node("synthesizer", create_synthesizer_node(synthesizer_llm or llm, ticker))
    workflow.add_node("verifier", create_verifier_node())

    # Set entry point
    workflow.set_entry_point("router")

    # Add edges
    workflow.add_conditional_edges("router", route_by_complexity)
    workflow.add_edge("react_agent", "verifier")
    # Planner fans out one Send per plan step → worker (parallel within one
    # superstep). If the plan is empty, dispatch_steps routes straight to
    # synthesizer instead, bypassing the reconciler; if planning failed, to
    # the ReAct agent.
    workflow.add_conditional_edges(
        "planner", dispatch_steps, ["worker", "synthesizer", "react_agent"]
    )
    # All workers join at the reconciler, then synthesize. The reconciler is
    # pure Python (no LLM) — it groups step_results by filing_ref and emits a
    # structured `conflicts` list for the synthesizer to surface explicitly.
    workflow.add_edge("worker", "reconciler")
    workflow.add_edge("reconciler", "synthesizer")
    workflow.add_edge("synthesizer", "verifier")
    # Pure Python (no LLM): checks the answer's figures against the filing.
    workflow.add_edge("verifier", END)

    return workflow.compile()


# =============================================================================
# Public API
# =============================================================================


class PlanningAgent:
    """
    Wrapper that provides a consistent interface for the planning workflow.

    Two execution modes:
    - invoke(): runs to completion, returns the final result
    - stream(): async generator yielding events as the graph executes
    """

    # Human-readable descriptions for each graph node
    _NODE_MESSAGES = {
        "router": "Classifying query complexity...",
        "planner": "Planning analysis steps...",
        "worker": "Executing analysis step...",
        "reconciler": "Reconciling step results...",
        "react_agent": "Processing query...",
        "synthesizer": "Synthesizing final response...",
    }

    def __init__(
        self,
        workflow: StateGraph,
        ticker: str,
        tool_count: Optional[int] = None,
    ):
        self.workflow = workflow
        self.ticker = ticker
        # How many tools the graph was built with (None when unknown).
        self.tool_count = tool_count

    def _build_initial_state(self, messages: List[BaseMessage]) -> AnalysisState:
        """Build the initial state dict. Shared by invoke() and stream()."""
        return {
            "messages": messages,
            "ticker": self.ticker,
            "query_complexity": "",
            "classification": None,
            "plan": None,
            "step_results": {},
            "conflicts": [],
            "final_response": "",
            "figure_checks": [],
        }

    async def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a query through the planning workflow, returning only the result.

        Args:
            inputs: Dict with "messages" key containing conversation history

        Returns:
            Dict with "messages" (the updated conversation) and
            "figure_checks" (the answer's checked figures, as JSON dicts)
        """
        messages = inputs.get("messages", [])
        initial_state = self._build_initial_state(messages)

        final_state = await self.workflow.ainvoke(initial_state)

        checks = final_state.get("figure_checks") or []
        response = final_state.get("final_response", "")
        if response:
            return {"messages": messages + [AIMessage(content=response)], "figure_checks": checks}

        return {"messages": messages, "figure_checks": checks}

    def _worker_tool_events(
        self,
        state_update: Dict[str, Any],
        plan: Optional[QueryPlan],
    ) -> Generator[Dict[str, Any], None, None]:
        """Convert a worker node's state delta into one tool event per step.

        Send-based fan-out emits one updates-mode chunk per worker. Each
        worker's `step_results` delta carries exactly one (step_id → result)
        entry — but iterating defensively handles the case where multiple
        workers' updates get coalesced into a single emission.
        """
        if not plan:
            return
        delta_results: Dict[int, Any] = state_update.get("step_results") or {}
        steps_by_id = {s.id: s for s in plan.steps}
        total = len(plan.steps)
        for step_id in delta_results:
            step = steps_by_id.get(step_id)
            if step is None:
                continue
            yield {
                "type": "tool",
                "node": "worker",
                "tool": step.tool,
                "action": step.action,
                "step": step.id,
                "total": total,
            }

    async def stream(
        self,
        inputs: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Async generator yielding streaming events via LangGraph's native astream().

        Subscribes to two stream modes:
        - "updates": {node_name: state_delta} after each node completes →
          node, tool and response events.
        - "custom": whatever the synthesizer writes through get_stream_writer()
          → thinking and token events. Without this mode the writer has no
          subscriber, so the synthesizer falls back to a single ainvoke and the
          client never sees partial output.

        ``config`` is a LangChain RunnableConfig forwarded to the graph. Pass
        ``metadata={"session_id": ...}`` to group runs into a LangSmith thread.

        Events yielded:
        - {"type": "node",     "node": str, "message": str}
        - {"type": "tool",     "node": str, "tool": str, "action": str, "step": int, "total": int}
        - {"type": "thinking", "message": str}
        - {"type": "token",    "message": str}
        - {"type": "response", "message": str}
        - {"type": "figure_checks", "checks": [FigureCheck JSON]}: after the
          response, only when a figure was checked

        The verifier runs after the response is sent, so it gets no "node"
        event: a status update then would open a new, never-closed bubble in
        the client.
        """
        messages = inputs.get("messages", [])
        initial_state = self._build_initial_state(messages)
        current_plan: Optional[QueryPlan] = None

        async for mode, chunk in self.workflow.astream(
            initial_state, stream_mode=["updates", "custom"], config=config
        ):
            if mode == "custom":
                yield chunk
                continue

            # chunk is {node_name: state_delta}
            for node_name, state_update in chunk.items():
                if node_name == "verifier":
                    checks = state_update.get("figure_checks")
                    if checks:
                        yield {"type": "figure_checks", "checks": checks}
                    continue

                yield {
                    "type": "node",
                    "node": node_name,
                    "message": self._NODE_MESSAGES.get(
                        node_name, f"Running {node_name}..."
                    ),
                }

                plan_update = state_update.get("plan")
                if plan_update is not None:
                    current_plan = plan_update

                if node_name == "worker":
                    for event in self._worker_tool_events(state_update, current_plan):
                        yield event

                final = state_update.get("final_response")
                if final:
                    # Safety net: ensure response is always a string
                    yield {"type": "response", "message": extract_text(final)}


def create_planning_agent(
    ticker: str,
    llm: BaseChatModel,
    tavily_api_key: Optional[str] = None,
    synthesizer_llm: Optional[BaseChatModel] = None,
    user_id: str | None = None,
    search_budget: Optional[Callable[[], Awaitable[bool]]] = None,
) -> PlanningAgent:
    """
    Create a planning-enabled agent for financial analysis.

    Args:
        ticker: Company ticker symbol
        llm: Main LLM for tool-calling nodes (no thinking enabled)
        tavily_api_key: Optional Tavily API key for web research tools
        synthesizer_llm: Optional thinking-enabled LLM for synthesis only.
             Gemini's thought signatures conflict with tool calls, so thinking
             must be isolated to the synthesizer which doesn't call tools.
        user_id: Anonymous user ID for scoping briefing queries
        search_budget: Free-trial search meter — see `create_research_tools`

    Returns:
        PlanningAgent instance with invoke() and stream() methods
    """
    tools = _create_tools(ticker, llm, tavily_api_key, user_id=user_id, search_budget=search_budget)
    workflow = create_planning_workflow(
        llm, ticker, tavily_api_key, synthesizer_llm,
        user_id=user_id, search_budget=search_budget, tools=tools,
    )
    return PlanningAgent(workflow, ticker, tool_count=len(tools))


# =============================================================================
# Backward Compatibility
# =============================================================================


def create_sec_qa_agent(
    ticker: str,
    llm: BaseChatModel,
    tavily_api_key: Optional[str] = None,
    synthesizer_llm: Optional[BaseChatModel] = None,
    user_id: str | None = None,
    search_budget: Optional[Callable[[], Awaitable[bool]]] = None,
) -> PlanningAgent:
    """
    Create a Q&A agent with planning capabilities.

    This maintains backward compatibility with existing code while
    providing the new planning functionality.
    """
    return create_planning_agent(
        ticker, llm, tavily_api_key, synthesizer_llm, user_id=user_id, search_budget=search_budget
    )
