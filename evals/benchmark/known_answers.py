"""Known-answer scoring: does an answer state the filing's figures correctly?

A question's ``expected`` names figures (concept, fiscal period, form), never
values. After the answer is written, the facts of the company's latest filings
are read from XBRL (``filing_facts``) and the answer is run through the same
deterministic checker the chat uses (``check_figures``). No LLM is involved, and
the value can't go stale because it is read at scoring time.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Collection, Sequence
from typing import Any

from agents.sec_workflow.statement_facts import StatementFact, filing_facts
from agents.sec_workflow import analysis_cache
from agents.verification.figures import FREE_CASH_FLOW, FigureCheck, check_figures, company_names
from evals.benchmark.common import describe_error, scrub_secrets
from evals.benchmark.questions import LATEST_FY, Expected
from evals.benchmark.schemas import FigureOutcome, QuestionResult

_FISCAL_YEAR_LABEL = re.compile(r"FY\d{4}")


def _resolve_period(item: Expected, facts: Sequence[StatementFact]) -> str | None:
    """The fiscal period label ``item`` names in the ``item.form`` filing's
    facts, or None when the filing doesn't report ``item.concept`` for it.
    ``latest_fy`` is the newest fiscal year that filing covers."""
    pool = [f for f in facts if f.form == item.form]
    if item.fiscal_period == LATEST_FY:
        years = [f for f in pool if _FISCAL_YEAR_LABEL.fullmatch(f.fiscal_period)]
        if not years:
            return None
        period = max(years, key=lambda f: f.period_end).fiscal_period
    else:
        period = item.fiscal_period
    if FREE_CASH_FLOW in item.concepts:
        # Computed from two lines by the checker; there is no fact to look up.
        return period if any(f.fiscal_period == period for f in pool) else None
    reported = any(f.concept in item.concepts and f.fiscal_period == period for f in pool)
    return period if reported else None


def score_answer(
    answer: str | None,
    expected: Sequence[Expected],
    facts: Sequence[StatementFact],
    entity_names: Collection[str] = (),
) -> list[FigureOutcome]:
    """One outcome per ``expected`` item, in order.

    Only the ``item.form`` filing's facts are used for an item, so a 10-K
    expectation is never satisfied by a 10-Q's line. ``wrong`` beats ``correct``
    when the answer states the figure both ways. ``entity_names`` are the
    company's own names (``company_names``), so "Apple reported revenue of …"
    is checked rather than read as another company's figure.
    """
    checks_by_form: dict[str, list[FigureCheck]] = {}
    outcomes: list[FigureOutcome] = []
    for item in expected:
        base = dict(concept=item.concept, fiscal_period=item.fiscal_period, form=item.form)
        resolved = _resolve_period(item, facts)
        if resolved is None:
            outcomes.append(FigureOutcome(**base, status="unresolved"))
            continue
        if answer is None:
            outcomes.append(FigureOutcome(**base, resolved_period=resolved, status="missing"))
            continue
        if item.form not in checks_by_form:
            checks_by_form[item.form] = check_figures(
                answer, [f for f in facts if f.form == item.form], entity_names=entity_names
            )
        relevant = [
            c for c in checks_by_form[item.form]
            if c.concept in item.concepts and c.fiscal_period == resolved
        ]
        if any(c.status == "mismatch" for c in relevant):
            status = "wrong"
        elif relevant:
            status = "correct"
        else:
            status = "missing"
        outcomes.append(FigureOutcome(
            **base, resolved_period=resolved, status=status, checks=[c.to_json() for c in relevant],
        ))
    return outcomes


async def score_result(result: QuestionResult, expected: Sequence[Expected]) -> None:
    """Fill ``result.figures`` for a question with ``expected`` figures.

    Never raises: facts that can't be read (EDGAR down, no XBRL) leave every
    item ``unresolved`` and add a line to ``result.errors``, so the question's
    answer and metrics are kept. ``filing_facts`` is blocking, so it runs on a
    worker thread.
    """
    if not expected:
        return
    try:
        facts, names = await asyncio.to_thread(_facts_and_names, result.ticker)
    except Exception as e:
        result.errors.append(scrub_secrets(f"known-answer scoring skipped: {describe_error(e)}"))
        facts, names = [], (result.ticker,)
    result.figures = score_answer(result.answer, expected, facts, names)


def _facts_and_names(ticker: str) -> tuple[list[StatementFact], tuple[str, ...]]:
    """The filing facts and the company's own names, the way the chat
    verifier reads them: the name comes from the retriever ``filing_facts``
    just loaded, so it costs no further EDGAR request."""
    facts = filing_facts(ticker)
    try:
        name = analysis_cache.get_retriever(ticker).company.name
    except Exception:
        name = None
    return facts, company_names(ticker, name)


def figures_tally(results: Sequence[QuestionResult]) -> dict[str, Any] | None:
    """Counts over every scored figure of ``results`` and the report line, or
    None when no question had ``expected`` figures (older runs, or none asked)."""
    outcomes = [o for r in results for o in (r.figures or [])]
    if not outcomes:
        return None
    count = {s: sum(o.status == s for o in outcomes) for s in ("correct", "wrong", "missing", "unresolved")}
    text = f"{count['correct']}/{len(outcomes)} correct, {count['wrong']} wrong, {count['missing']} missing"
    if count["unresolved"]:
        text += f", {count['unresolved']} unresolved"
    return {"expected": len(outcomes), **count, "text": text}
