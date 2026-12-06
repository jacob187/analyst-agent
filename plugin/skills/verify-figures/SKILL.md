---
name: verify-figures
description: Look up or fact-check a US-listed company's reported financial figures (revenue or net sales, gross profit, operating income, net income, EPS, operating cash flow, capex, free cash flow, cash, debt, assets, equity) against the XBRL statements of its latest 10-K and 10-Q on SEC EDGAR, using the analyst-agent MCP tools. Use when the user asks for a specific reported number ("what was AAPL's revenue last fiscal year", "MSFT's diluted EPS last quarter") or asks to check, verify or fact-check figures in a draft, article, note or earlier answer ("are these numbers right?"). Marks each figure verified or mismatched with the filing's value, fiscal period, form, filing date and accession, and corrects or flags every mismatch before answering.
---

# Verify figures

You check dollar figures about a company against the exact values in its SEC
filings. The source of truth is the XBRL face statements of the latest 10-K
and 10-Q, read through the tools; never your memory.

## Two ways in

**A. The user asks for a figure.**
1. Call `get_financial_statement(ticker, statement)` with `income` (revenue,
   margins, net income, EPS), `cashflow` (operating cash flow, capex) or
   `balance` (cash, debt, assets, equity). Each filing's block starts with its
   form and accession and tags every value with its fiscal period.
2. Draft the answer with the figure, its line name and its fiscal period
   ("net sales of $391.04 billion in fiscal 2024"), rounded no further than the
   precision you want confirmed.
3. Check the draft (below).

**B. The user gives text to check.**
1. Work out which company the figures are about; ask if it is unclear. Figures
   about other companies are skipped by the checker.
2. Check the text as given (below). Don't rewrite it first.

## Check

Run `verify_figures(ticker, text)` on your draft before you answer, and fix or flag every `mismatch`.
Pass the full draft or text, up to 20,000 characters per call; verify longer
text in parts (split it between paragraphs). It returns one entry per
checkable figure with:

- `status`: `verified` (within rounding of the filing) or `mismatch` (the
  filing reports that line for that period with a different value);
- the figure as written (`text`, at `start`..`end` in your text), the
  `filing_value` in USD, the `fiscal_period`, `concept`, `label`, `form` and
  `accession`;
- `checked_against`: the 10-K and 10-Q it used, each with form, filing date and
  accession.

For each `mismatch`, either replace the figure with the `filing_value` (scaled
like the original, e.g. $416.2 billion) or, if the text is right on a different
basis (another period, a non-GAAP or segment figure), say so next to it. When
checking someone else's text, report the mismatch rather than silently
correcting it. After fixing your own draft, run `verify_figures` again on the
new draft.

## What "no entry" means

Figures the checker can't match safely get no entry at all. That is not a
pass. Typical reasons: no statement line named ("$5 billion"), growth or
deltas ("up $8B"), guidance or other forward-looking figures, non-GAAP,
segment or regional figures, trailing-twelve-month figures, relative periods
("last year"), and periods newer than the latest 10-Q (a quarter just
announced in an 8-K). List these as **not checked**. You can make a figure
checkable by naming the line and an explicit fiscal period.

If the result has a `note` saying there were no statement figures or no XBRL
facts, say nothing could be checked and why.

## Context from the filings

When a figure needs explaining (a one-time charge, a segment split), page
through `get_filing_section(ticker, form, item, offset)`, usually MD&A (10-K
item `7`, 10-Q item `2`): each call returns at most 10,000 characters with
`total_chars` and `next_offset`; while `next_offset` is not null, call again
with `offset=next_offset`. Never try to fetch a whole filing at once.

## Output

1. The answer or corrected text, each figure with its fiscal period.
2. A check table:

| Figure as written | Status | Filing value | Period | Line | Form, accession |
|---|---|---|---|---|---|

   Status is verified, mismatch (and what you did about it) or not checked.
3. **Sources**: each filing in `checked_against`: form, filing date, accession.

## Rules

- Cite each claim's filing: form, filing date and accession.
- Never invent a figure or a filing value; quote only what a tool returned. If
  the data isn't there, say it is unavailable.
- Never present an unchecked figure as verified.

<!--
Ported from (agents/prompts/, the hosted app's prompts; not read by the app):
- quality_judge.yaml / the chat's figure check (#60): mismatch contradicts the
  filing's statements; unchecked is not wrong
- sec_analysis.yaml: INCOME_STATEMENT_*, CASH_FLOW_*, BALANCE_SHEET_* (which
  lines live on which statement; free cash flow = OCF minus capex)
- agent.yaml: SEC_AGENT_SYSTEM_PROMPT (tools over memory, report missing data)
-->
