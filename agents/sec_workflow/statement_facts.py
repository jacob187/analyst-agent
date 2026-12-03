"""Face-statement XBRL facts from a company's latest 10-K and 10-Q.

``filing_facts(ticker)`` reads the income, balance and cash-flow statements of
each latest filing through edgartools and returns one ``StatementFact`` per
valued line item and period. Chat statement tools and the figure checker both
read these, so a dollar figure in an answer can be traced to a statement line.

edgartools 5.61.1 shapes this module relies on (``Statement.to_dataframe``):

- ``view="summary"`` drops dimensional rows; abstract headers stay
  (``abstract=True``). The default (detailed) view mixes segment, VIE and
  fair-value rows into the face lines.
- Period columns are named by end date: ``"2025-09-27"`` for an instant
  (balance sheet), ``"2025-09-27 (FY)"`` / ``"(Q3)"`` / ``"(YTD)"`` for a
  duration. The ``(Qn)`` number is edgartools' guess and is not used here.
- Values are in units (dollars, not thousands or millions), with the sign as
  the filing presents it (``presentation=True``: cash outflows negative).
- ``include_unit=True`` adds a ``unit`` column named from the unit id
  (``usd``, ``usdPerShare``, ``shares``); ``XBRL.units`` maps each id to its
  measure (``iso4217:USD``).
- ``XBRL.entity_info`` carries the filing's DEI: ``fiscal_year``
  (DocumentFiscalYearFocus, e.g. ``"2025"``), ``fiscal_period`` (``"FY"``,
  ``"Q1"``..``"Q3"``) and ``document_period_end_date`` (``"2025-09-27"``).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd

from agents.sec_workflow import analysis_cache

logger = logging.getLogger(__name__)

StatementKind = Literal["income", "balance", "cashflow"]

# Statement kind → edgartools ``Financials`` accessor.
_STATEMENTS: tuple[tuple[StatementKind, str], ...] = (
    ("income", "income_statement"),
    ("balance", "balance_sheet"),
    ("cashflow", "cash_flow_statement"),
)

# edgartools' names (``include_unit=True``) for USD amounts and USD per share.
USD_UNITS = frozenset({"usd", "usdPerShare"})

_COLUMN_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?: \((FY|YTD|Q[1-4])\))?$")
_FOCUS_RE = re.compile(r"^(?:FY|Q[1-4])$")
_DAYS_PER_QUARTER = 365.25 / 4
# A column more than this many quarters off a fiscal quarter end (52/53-week
# years drift a week) is some other date, e.g. an acquisition-date instant.
_QUARTER_SLACK = 0.25


@dataclass(frozen=True)
class StatementFact:
    """One face-statement line item for one period of one filing."""

    statement: StatementKind
    concept: str  # edgartools form, e.g. "us-gaap_NetIncomeLoss"
    label: str  # as the filing labels the line
    period_end: date
    fiscal_period: str  # "FY2025", "Q3 FY2025", "9M FY2025" (year to date)
    value: float  # USD (or USD per share), sign as presented
    form: str
    accession: str


def _flag(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].fillna(False).astype(bool)


def face_statement(stmt) -> pd.DataFrame:
    """The face of an edgartools ``Statement``: its summary view (with a
    ``unit`` column) minus abstract headers and dimensional rows. Empty when
    the statement has no data."""
    df = stmt.to_dataframe(view="summary", include_unit=True)
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    return df[~(_flag(df, "abstract") | _flag(df, "dimension"))].reset_index(drop=True)


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip()[:10])


def fiscal_period_labels(
    columns: Iterable[Any],
    *,
    statement: StatementKind,
    fiscal_year: Any,
    fiscal_period: Any,
    period_end: Any,
) -> dict[str, str]:
    """Fiscal-period label per period column of a face statement.

    Labels come from the filing's own DEI, not calendar dates: the column
    ending on ``period_end`` (DocumentPeriodEndDate) is ``fiscal_period`` of
    ``fiscal_year`` (DocumentFiscalYearFocus), and every other column is
    placed by how many fiscal quarters before it ends. So a September
    year-end filer's 2025-09-27 column is ``FY2025`` and its 2025-06-28
    quarter ``Q3 FY2025``. Durations are ``FY2025`` (annual), ``Q3 FY2025``
    (quarter) or ``9M FY2025`` (year to date); balance-sheet instants are
    ``FY2025`` at a year end, else ``Q3 FY2025``.

    Columns that can't be placed are left out, and so is every column when
    the DEI is missing or malformed.
    """
    try:
        fy = int(str(fiscal_year).strip())
        focus = str(fiscal_period).strip().upper()
        doc_end = _as_date(period_end)
    except (TypeError, ValueError):
        return {}
    if not _FOCUS_RE.match(focus):
        return {}
    anchor = fy * 4 + (4 if focus == "FY" else int(focus[1])) - 1

    labels: dict[str, str] = {}
    for column in columns:
        match = _COLUMN_RE.match(str(column))
        if not match:
            continue
        end, kind = date.fromisoformat(match[1]), match[2]
        if (kind is None) != (statement == "balance"):
            continue  # balance sheets are instants, the others durations
        quarters = (doc_end - end).days / _DAYS_PER_QUARTER
        if abs(quarters - round(quarters)) > _QUARTER_SLACK:
            continue
        year, quarter = divmod(anchor - round(quarters), 4)
        quarter += 1
        if kind is None:
            label = f"FY{year}" if quarter == 4 else f"Q{quarter} FY{year}"
        elif kind == "FY":
            label = f"FY{year}" if quarter == 4 else None
        elif kind == "YTD":
            label = f"{3 * quarter}M FY{year}" if quarter in (2, 3) else None
        else:
            label = f"Q{quarter} FY{year}"
        if label:
            labels[str(column)] = label
    return labels


def facts_from_statement(
    df: pd.DataFrame,
    *,
    statement: StatementKind,
    form: str,
    accession: str,
    fiscal_periods: Mapping[str, str],
    usd_units: Collection[str] = USD_UNITS,
) -> list[StatementFact]:
    """Facts from a face statement (``face_statement``): one per USD line and
    labelled period column, in statement order. Null and non-numeric cells,
    non-USD rows (shares, other currencies) and columns missing from
    ``fiscal_periods`` are skipped. A concept listed more than once (the cash
    roll-forward's beginning and ending balance) keeps its last row, the
    period-end value."""
    if df is None or df.empty or "unit" not in df.columns:
        return []
    rows = df[~(_flag(df, "abstract") | _flag(df, "dimension")) & df["unit"].isin(usd_units)]
    rows = rows.drop_duplicates("concept", keep="last")
    columns = [
        (column, label, date.fromisoformat(_COLUMN_RE.match(column)[1]))
        for column, label in fiscal_periods.items()
        if column in rows.columns and _COLUMN_RE.match(column)
    ]
    values = {column: pd.to_numeric(rows[column], errors="coerce") for column, _, _ in columns}

    facts: list[StatementFact] = []
    for position, (concept, label) in enumerate(zip(rows["concept"], rows["label"])):
        for column, fiscal_period, period_end in columns:
            value = values[column].iloc[position]
            if pd.isna(value) or not math.isfinite(value):
                continue
            facts.append(StatementFact(
                statement=statement,
                concept=str(concept),
                label=str(label),
                period_end=period_end,
                fiscal_period=fiscal_period,
                value=float(value),
                form=form,
                accession=accession,
            ))
    return facts


def _usd_unit_names(units: Mapping[str, Mapping[str, Any]]) -> frozenset[str]:
    """``unit`` column names whose every XBRL unit is denominated in USD.
    The column is named from the unit id, not its measure, and a
    ``U-Monetary`` id reads ``usd`` whatever its currency."""
    from edgar.xbrl.core import get_unit_display_name, unit_currency

    currencies: dict[str, set[str | None]] = {}
    for unit_id, info in (units or {}).items():
        currencies.setdefault(get_unit_display_name(unit_id), set()).add(unit_currency(info))
    return frozenset(name for name, found in currencies.items() if found == {"USD"})


def _read_facts(financials, metadata) -> dict[str, Any]:
    """Every face-statement fact of one filing. Raises when the filing has
    no XBRL (``financials.xb`` is None); ``found`` is False when a statement
    failed to load. Neither is memoized, so the next call reads again."""
    xbrl = financials.xb
    info = xbrl.entity_info or {}
    usd_units = _usd_unit_names(xbrl.units)
    facts: list[StatementFact] = []
    complete = True
    for statement, accessor in _STATEMENTS:
        try:
            stmt = getattr(financials, accessor)()
            if stmt is None:
                continue
            df = face_statement(stmt)
        except Exception as e:
            logger.warning("[%s] %s %s statement failed to load: %s",
                           metadata.accession, metadata.form, statement, e)
            complete = False
            continue
        labels = fiscal_period_labels(
            df.columns,
            statement=statement,
            fiscal_year=info.get("fiscal_year"),
            fiscal_period=info.get("fiscal_period"),
            period_end=info.get("document_period_end_date"),
        )
        facts.extend(facts_from_statement(
            df, statement=statement, form=metadata.form, accession=metadata.accession,
            fiscal_periods=labels, usd_units=usd_units,
        ))
    return {"found": complete, "facts": facts}


def filing_facts(ticker: str, forms=("10-K", "10-Q")) -> list[StatementFact]:
    """Face-statement facts of ``ticker``'s latest filing of each of
    ``forms``, read once per accession (memoized on the shared retriever).

    Blocking (edgartools): call from a worker thread. A form the company
    hasn't filed, or a filing without XBRL or without one of the
    statements, contributes nothing. Raises only if the company can't be
    loaded (``analysis_cache.get_retriever``).
    """
    retriever = analysis_cache.get_retriever(ticker)
    facts: list[StatementFact] = []
    for form in forms:
        try:
            facts.extend(retriever.xbrl_extract(form, "statement_facts", _read_facts)["facts"])
        except Exception as e:
            logger.info("[%s] no %s statement facts: %s", ticker, form, e)
    return facts
