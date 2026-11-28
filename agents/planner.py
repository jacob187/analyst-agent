"""Query planner for decomposing complex financial analysis queries into executable steps."""

import logging
import os
from typing import Dict, List, Literal, Optional, Sequence
from pydantic import BaseModel, ConfigDict, Field, field_validator
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from agents.llm_factory import structured_llm

from agents.prompts import (
    QUERY_PLANNER_SYSTEM_PROMPT,
    QUERY_CLASSIFIER_PROMPT,
    TOOL_CAPABILITIES,
)

logger = logging.getLogger(__name__)

# Hard caps on planner output. Prevent a single adversarial WS chat query from
# producing an unbounded plan that fans out unlimited LLM-tool calls (the
# WS chat path bypasses the REST rate limiter — it counts messages, not LLM
# calls). Env-overridable for power users.
MAX_PLAN_STEPS = int(os.getenv("MAX_PLAN_STEPS", "15"))
MAX_STEP_ARGS = 10


class ToolArgument(BaseModel):
    """One named argument for a step's tool.

    Arguments are a list of name/value pairs rather than an open ``dict``:
    Claude's json_schema mode closes every object (``additionalProperties:
    false``), so an open dict could only ever come back empty, and OpenAI's
    strict mode rejects open objects outright. Values are text; each tool's
    args schema coerces them (e.g. ``days``).
    """

    model_config = ConfigDict(coerce_numbers_to_str=True)

    name: str = Field(description="Argument name, as listed under TOOL ARGUMENTS", max_length=100)
    value: str = Field(description="Argument value", max_length=1000)


class AnalysisStep(BaseModel):
    """A single step in an analysis plan."""

    id: int = Field(description="Step number")
    action: str = Field(description="What to do in this step", max_length=500)
    tool: str = Field(description="Which tool to use", max_length=100)
    rationale: str = Field(description="Why this step is needed", max_length=500)
    depends_on: List[int] = Field(
        default_factory=list,
        description="IDs of steps this depends on",
        max_length=20,
    )
    args: List[ToolArgument] = Field(
        default_factory=list,
        description="Arguments for the tool; empty for tools that take none",
        max_length=MAX_STEP_ARGS,
    )

    def args_dict(self) -> Dict[str, str]:
        """The step's arguments as a dict; a repeated name keeps its last value."""
        return {arg.name.strip(): arg.value for arg in self.args}


class QueryClassification(BaseModel):
    """Classification of query complexity."""

    complexity: Literal["simple", "moderate", "complex", "unclear"] = Field(
        description="Query complexity level. Use 'unclear' for gibberish, random characters, or messages that are not a coherent question about the company."
    )
    reasoning: str = Field(
        description="Brief explanation of why this complexity level",
        max_length=1000,
    )
    estimated_tools: int = Field(
        description="Estimated number of tools needed", ge=0, le=20
    )


class QueryPlan(BaseModel):
    """A complete plan for answering a financial analysis query."""

    query_type: str = Field(
        description="Type of query: simple, moderate, or complex",
        max_length=50,
    )
    requires_planning: bool = Field(
        description="Whether this query needs multi-step planning"
    )
    # The cap is advertised in the schema but enforced by trimming, not by
    # validation: Claude's native JSON-schema mode can't enforce maxItems (it
    # moves it into the description), and rejecting an over-long plan failed
    # the whole query.
    steps: List[AnalysisStep] = Field(
        default_factory=list,
        description="Ordered steps to execute",
        json_schema_extra={"maxItems": MAX_PLAN_STEPS},
    )
    synthesis_approach: str = Field(
        default="",
        description="How to combine results from multiple steps",
        max_length=2000,
    )

    @field_validator("steps")
    @classmethod
    def _trim_to_max_steps(cls, steps: List[AnalysisStep]) -> List[AnalysisStep]:
        """Keep the first MAX_PLAN_STEPS steps and drop dependencies on the rest."""
        if len(steps) <= MAX_PLAN_STEPS:
            return steps
        kept = steps[:MAX_PLAN_STEPS]
        dropped_ids = {s.id for s in steps[MAX_PLAN_STEPS:]} - {s.id for s in kept}
        logger.warning(
            "Planner returned %d steps; keeping the first %d (MAX_PLAN_STEPS)",
            len(steps),
            MAX_PLAN_STEPS,
        )
        return [
            s.model_copy(update={"depends_on": [d for d in s.depends_on if d not in dropped_ids]})
            for s in kept
        ]


NO_TOOL_ARGUMENTS = "None of the available tools take arguments; leave every step's args empty."


def describe_tool_arguments(tools: Sequence[BaseTool]) -> str:
    """List each tool's arguments for the planner prompt, read from its args schema.

    One line per argument: ``- tool: arg — description Default: value.`` Tools
    without arguments (or without a Pydantic args schema) are left out.
    """
    lines = []
    for tool in tools:
        schema = getattr(tool, "args_schema", None)
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            continue
        for name, field in schema.model_fields.items():
            line = f"- {tool.name}: {name} — {field.description or ''}".rstrip()
            default = field.get_default(call_default_factory=True)
            if default not in (None, ""):
                line += f" Default: {default}."
            lines.append(line)
    return "\n".join(lines) or NO_TOOL_ARGUMENTS


class QueryPlanner:
    """Plans and decomposes complex financial analysis queries."""

    def __init__(
        self,
        llm: BaseChatModel,
        ticker: str,
        has_research_tools: bool = False,
        tools: Optional[Sequence[BaseTool]] = None,
    ):
        self.llm = llm
        self.ticker = ticker
        self.has_research_tools = has_research_tools
        self.tool_arguments = describe_tool_arguments(tools or [])
        self.plan_llm = structured_llm(llm, QueryPlan)
        self.classify_llm = structured_llm(llm, QueryClassification)

    def classify_query(self, query: str) -> QueryClassification:
        """
        Use LLM to classify query complexity.

        Returns classification with complexity level, reasoning, and estimated tools.
        """
        research_note = (
            "Research tools ARE available (web search, news, competitors, trends)."
            if self.has_research_tools
            else "Research tools are NOT available."
        )

        prompt = QUERY_CLASSIFIER_PROMPT.format(
            ticker=self.ticker,
            tool_capabilities=TOOL_CAPABILITIES,
            research_note=research_note,
            query=query,
        )

        return self.classify_llm.invoke(prompt)

    def create_plan(self, query: str) -> QueryPlan:
        """
        Analyze a query and create an execution plan.

        For simple queries (single tool needed), returns a minimal plan.
        For complex queries, decomposes into multiple steps.
        """
        research_note = (
            "Research tools (web_search, deep_research, get_company_news, "
            "analyze_competitors, get_industry_trends) ARE available."
            if self.has_research_tools
            else "Research tools are NOT available. Only use SEC and stock market tools."
        )

        prompt = QUERY_PLANNER_SYSTEM_PROMPT.format(
            ticker=self.ticker,
            tool_capabilities=TOOL_CAPABILITIES,
            research_note=research_note,
            tool_arguments=self.tool_arguments,
            max_steps=MAX_PLAN_STEPS,
            query=query,
        )

        plan = self.plan_llm.invoke(prompt)
        return plan

    def should_plan(self, query: str) -> tuple[bool, QueryClassification]:
        """
        Determine if a query needs multi-step planning.

        Returns (should_plan, classification).
        """
        classification = self.classify_query(query)

        # Simple queries with 1 tool don't need planning
        should_plan = (
            classification.complexity != "simple"
            or classification.estimated_tools > 1
        )

        return should_plan, classification


def create_planner(
    llm: BaseChatModel,
    ticker: str,
    has_research_tools: bool = False,
    tools: Optional[Sequence[BaseTool]] = None,
) -> QueryPlanner:
    """Factory function to create a QueryPlanner instance."""
    return QueryPlanner(llm, ticker, has_research_tools, tools)
