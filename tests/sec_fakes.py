"""Test fakes for the SEC analysis cache: an in-memory EDGAR (edgartools-shaped
``Company`` / filing / TenK / TenQ / EightK objects, with XBRL statements
shaped like edgartools 5.61.1's) and a chat model that counts calls at the
LLM boundary.

``FakeEdgar.install(monkeypatch)`` swaps edgartools' ``Company`` inside
``agents.sec_workflow.get_SEC_data``, so the real ``SECDataRetrieval`` runs
against these objects with no network. ``FakeEdgar.requests`` counts filing
index lookups; ``FakeEdgar.companies`` counts ``Company`` builds (each one an
EDGAR submissions request in production).

Like EDGAR, a company's submissions are a recent page (the newest
``FakeEdgar.recent_size`` filings, fetched with the ``Company``) plus older
pages that edgartools downloads only on a full load (``get_filings`` with
``trigger_full_load=True``, its default); ``FakeEdgar.page_downloads`` counts
those older-page requests.
"""

from __future__ import annotations

import asyncio
import calendar
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agents.sec_workflow.sec_llm_models import (
    BalanceSheetAnalysis,
    BusinessOverviewAnalysis,
    CashFlowAnalysis,
    CybersecurityAnalysis,
    EarningsAnalysis,
    IncomeStatementAnalysis,
    LegalProceedingsAnalysis,
    MarketRiskAnalysis,
    MaterialEventAnalysis,
    MDnAAnalysis,
    RiskFactorAnalysis,
)

CIK = 320193
COMPANY_NAME = "TESTCO INC"


# ── edgartools-shaped filing objects ─────────────────────────────────────────


class _Statement:
    """edgartools ``Statement``. ``frame`` is the detailed view, shaped like
    edgartools 5.61.1's ``to_dataframe(include_unit=True)``."""

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def to_dataframe(self, view: str | None = None, include_unit: bool = False, **_kwargs) -> pd.DataFrame:
        df = self._frame
        if view == "summary" and "dimension" in df.columns:
            df = df[~df["dimension"]]
        if not include_unit and "unit" in df.columns:
            df = df.drop(columns="unit")
        return df.reset_index(drop=True)


@dataclass
class FakeXBRL:
    """edgartools ``XBRL``: the DEI ``entity_info`` and the ``units`` map."""

    entity_info: dict[str, Any]
    units: dict[str, dict[str, Any]]


class _Financials:
    """``TenK.financials`` / ``TenQ.financials``: XBRL statements. Like
    edgartools, every statement is None when the filing has no XBRL.

    - ``loads[name]``: statement accessor calls (one statement build each).
    - ``failures[name]``: the accessor raises this many times first.
    """

    def __init__(
        self,
        balance_sheet: pd.DataFrame | None,
        income_statement: pd.DataFrame | None = None,
        cashflow_statement: pd.DataFrame | None = None,
        xbrl: FakeXBRL | None = None,
    ):
        self._balance = balance_sheet
        self._income = income_statement
        self._cashflow = cashflow_statement
        self.xb = xbrl
        self.loads: Counter[str] = Counter()
        self.failures: dict[str, int] = {}

    def _statement(self, name: str, frame: pd.DataFrame | None):
        self.loads[name] += 1
        if self.failures.get(name, 0) > 0:
            self.failures[name] -= 1
            raise RuntimeError(f"transient failure building {name}")
        if self.xb is None or frame is None:
            return None
        return _Statement(frame)

    def balance_sheet(self):
        return self._statement("balance_sheet", self._balance)

    def income_statement(self):
        return self._statement("income_statement", self._income)

    def cash_flow_statement(self):
        return self._statement("cash_flow_statement", self._cashflow)

    def cashflow_statement(self):
        """Deprecated edgartools alias of ``cash_flow_statement``."""
        return self.cash_flow_statement()


class FakeReport:
    """TenK / TenQ: ``report["Item 1A"]`` → section text (None if absent).

    Like edgartools, ``sections`` parses the document on first access and
    caches it with an unlocked check-then-set, and ``__getitem__`` reads
    through ``sections``. Instrumentation for concurrency tests:

    - ``parses``: how many times the document was parsed.
    - ``reads[key]``: section extractions attempted per key.
    - ``parse_delay`` / ``read_delay``: seconds a parse / extraction blocks,
      so concurrent callers overlap.
    - ``gates[key]``: extraction of ``key`` sets ``entered[key]`` then waits
      for the gate.
    - ``failures[key]``: extraction of ``key`` raises this many times first
      (a transient EDGAR / parse error).
    - ``blanks[key]``: extraction of ``key`` returns None this many times
      first (edgartools finds no sections when the filing HTML didn't load).
    """

    def __init__(
        self,
        sections: dict[str, str],
        balance_sheet: pd.DataFrame | None,
        income_statement: pd.DataFrame | None = None,
        cashflow_statement: pd.DataFrame | None = None,
        xbrl: FakeXBRL | None = None,
    ):
        self._sections = sections
        self.financials = _Financials(balance_sheet, income_statement, cashflow_statement, xbrl)
        self._parsed: dict[str, str] | None = None
        self._count_lock = threading.Lock()
        self.parses = 0
        self.reads: Counter[str] = Counter()
        self.parse_delay = 0.0
        self.read_delay = 0.0
        self.gates: dict[str, threading.Event] = {}
        self.entered: dict[str, threading.Event] = {}
        self.failures: dict[str, int] = {}
        self.blanks: dict[str, int] = {}

    @property
    def sections(self) -> dict[str, str]:
        if self._parsed is None:
            with self._count_lock:
                self.parses += 1
            if self.parse_delay:
                time.sleep(self.parse_delay)
            self._parsed = dict(self._sections)
        return self._parsed

    def __getitem__(self, key: str) -> str | None:
        sections = self.sections
        with self._count_lock:
            self.reads[key] += 1
            fail = self.failures.get(key, 0) > 0
            if fail:
                self.failures[key] -= 1
            blank = self.blanks.get(key, 0) > 0
            if blank:
                self.blanks[key] -= 1
        if key in self.gates:
            self.entered.setdefault(key, threading.Event()).set()
            self.gates[key].wait()
        if self.read_delay:
            time.sleep(self.read_delay)
        if fail:
            raise RuntimeError(f"transient failure extracting {key}")
        if blank:
            return None
        return sections.get(key)


class _Earnings:
    """``EightK.earnings`` (edgartools ``EarningsRelease``) without tables."""

    detected_scale = "millions"
    income_statement = None
    balance_sheet = None
    cash_flow_statement = None

    def __init__(self, context: str):
        self._context = context

    def to_context(self, detail: str = "standard") -> str:
        return self._context


class FakeEightK:
    def __init__(self, items: dict[str, str], has_earnings: bool, filed: str):
        self._items = items
        self.items = list(items)
        self.has_earnings = has_earnings
        self.has_press_release = has_earnings
        self.content_type = "earnings" if has_earnings else "director_change"
        self.is_amendment = False
        self.date_of_report = filed
        self.earnings = _Earnings(f"Earnings release filed {filed}") if has_earnings else None
        self._count_lock = threading.Lock()
        self.reads: Counter[str] = Counter()
        self.read_delay = 0.0
        # Called (once) when the overview is built, e.g. to land a concurrent
        # refresh between the overview read and the analysis-input read.
        self.after_overview = None

    def to_context(self, detail: str = "standard") -> str:
        hook, self.after_overview = self.after_overview, None
        if hook is not None:
            hook()
        return f"8K: {COMPANY_NAME} Current Report\nItems: {', '.join(self.items)}"

    def __getitem__(self, item: str) -> str | None:
        with self._count_lock:
            self.reads[item] += 1
        if self.read_delay:
            time.sleep(self.read_delay)
        return self._items.get(item)


@dataclass
class FakeFiling:
    """``EntityFiling``: the attributes ``SECDataRetrieval`` reads + ``obj()``."""

    form: str
    accession_number: str
    filing_date: date
    report: Any
    period_of_report: str = "2026-09-30"
    cik: int = CIK
    company: str = COMPANY_NAME
    obj_calls: int = 0  # each one builds a fresh TenK/TenQ in edgartools
    obj_delay: float = 0.0  # seconds obj() blocks, so racing callers overlap

    def obj(self):
        self.obj_calls += 1
        if self.obj_delay:
            time.sleep(self.obj_delay)
        return self.report


# ── XBRL financial statements (edgartools 5.61.1 shapes) ─────────────────────
#
# TESTCO's fiscal year ends the last Saturday of September (52/53 weeks, like
# AAPL), so its fiscal and calendar years differ. A filing's statements cover
# the fiscal period its filing date implies (``reported_period``):
#
# - 10-K for FY y: income and cash flow for FY y, y-1, y-2 (``"<end> (FY)"``);
#   balance sheet at the FY y and FY y-1 year ends (``"<end>"``).
# - 10-Q for Qq FY y: the quarter and the same quarter a year earlier
#   (``"<end> (Qq)"``), year to date for both (``"<end> (YTD)"``, from Q2);
#   cash flow year to date (Q1: the quarter); balance sheet at the quarter end
#   and the FY y-1 year end.
#
# Rows are the detailed view: face lines, abstract headers and dimensional
# (segment / VIE) rows. Line values follow ``flow`` / ``stock`` below, so a
# test can compute any period's expected value.

FY_END_MONTH = 9


def _last_saturday(year: int, month: int) -> date:
    last = date(year, month, calendar.monthrange(year, month)[1])
    return last - timedelta(days=(last.weekday() - 5) % 7)


def fiscal_quarter_end(fiscal_year: int, quarter: int) -> date:
    """TESTCO's end of fiscal ``quarter`` (4: the year end) of ``fiscal_year``."""
    month = (FY_END_MONTH + 3 * quarter - 1) % 12 + 1
    return _last_saturday(fiscal_year if month <= FY_END_MONTH else fiscal_year - 1, month)


def reported_period(form: str, filed: date) -> tuple[int, int]:
    """``(fiscal year, quarter)`` a ``form`` filed on ``filed`` reports: the
    last year end (10-K, quarter 4) or other quarter end (10-Q) before it."""
    quarters = (4,) if form == "10-K" else (1, 2, 3)
    ends = [
        (fiscal_quarter_end(fy, q), fy, q)
        for fy in range(filed.year - 1, filed.year + 2) for q in quarters
    ]
    _, fy, q = max(end for end in ends if end[0] < filed)
    return fy, q


@dataclass(frozen=True)
class _Line:
    concept: str
    label: str
    level: int
    unit: str | None = "usd"
    # FY2024 value (millions of the unit; per-share: units) and its change per
    # fiscal year (flows) or per quarter (stocks). None: an abstract header
    # (``abstract=True``) or a line with no value (``nil``).
    base: float | None = None
    step: float = 0.0
    nil: bool = False
    kind: str = "flow"  # flow | stock | average | begin (roll-forward start)
    dimension: tuple[str, str, str] | None = None  # (axis, member, member label)


def flow(line: _Line, fiscal_year: int, months: int) -> float:
    """A duration line's value over ``months`` of ``fiscal_year`` (units)."""
    annual = line.base + line.step * (fiscal_year - 2024)
    if line.kind == "average":
        return annual * 1e6
    if line.unit == "usdPerShare":
        return round(annual * months / 12, 2)
    return annual * months / 12 * 1e6


def stock(line: _Line, fiscal_year: int, quarter: int) -> float:
    """An instant line's value at the end of ``quarter`` of ``fiscal_year`` (units)."""
    quarters_since_fy2024 = (fiscal_year - 2024) * 4 + quarter - 4
    return (line.base + line.step * quarters_since_fy2024) * 1e6


_PRODUCTS = ("srt_ProductOrServiceAxis", "us-gaap_ProductMember", "Products")
_SERVICES = ("srt_ProductOrServiceAxis", "us-gaap_ServiceMember", "Services")
_VIE = (
    "srt_ConsolidatedEntitiesAxis",
    "us-gaap_VariableInterestEntityPrimaryBeneficiaryMember",
    "Variable Interest Entity, Primary Beneficiary",
)
_CASH_RC = "us-gaap_CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"

INCOME_LINES = (
    _Line("us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax", "Net sales", 4,
          base=400_000, step=20_000),
    _Line("us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax", "Products", 5,
          base=300_000, step=12_000, dimension=_PRODUCTS),
    _Line("us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax", "Services", 5,
          base=100_000, step=8_000, dimension=_SERVICES),
    _Line("us-gaap_CostOfGoodsAndServicesSold", "Cost of sales", 4, base=216_000, step=8_000),
    _Line("us-gaap_GrossProfit", "Gross margin", 3, base=184_000, step=12_000),
    _Line("us-gaap_OperatingExpensesAbstract", "Operating expenses:", 3, unit=None),
    _Line("us-gaap_ResearchAndDevelopmentExpense", "Research and development", 5,
          base=32_000, step=4_000),
    _Line("us-gaap_SellingGeneralAndAdministrativeExpense", "Selling, general and administrative", 5,
          base=28_000),
    _Line("us-gaap_OperatingIncomeLoss", "Operating income", 4, base=124_000, step=8_000),
    _Line("us-gaap_NonoperatingIncomeExpense", "Other income/(expense), net", 4, base=-400, step=400),
    _Line("us-gaap_NetIncomeLoss", "Net income", 3, base=96_000, step=6_000),
    _Line("us-gaap_EarningsPerShareAbstract", "Earnings per share:", 3, unit=None),
    _Line("us-gaap_EarningsPerShareDiluted", "Diluted (in dollars per share)", 4, unit="usdPerShare",
          base=6.08, step=0.52),
    _Line("us-gaap_WeightedAverageNumberOfDilutedSharesOutstanding", "Diluted (in shares)", 4,
          unit="shares", base=15_400, step=-200, kind="average"),
)

BALANCE_LINES = (
    _Line("us-gaap_AssetsAbstract", "ASSETS:", 1, unit=None),
    _Line("us-gaap_CashAndCashEquivalentsAtCarryingValue", "Cash and cash equivalents", 4,
          base=30_000, step=500, kind="stock"),
    _Line("us-gaap_AccountsReceivableNetCurrent", "Accounts receivable, net", 4,
          base=33_000, step=250, kind="stock"),
    _Line("us-gaap_Assets", "Total assets", 2, base=360_000, step=2_000, kind="stock"),
    _Line("us-gaap_Assets", "Total assets", 3, base=4_000, step=50, kind="stock", dimension=_VIE),
    _Line("us-gaap_LiabilitiesAndStockholdersEquityAbstract", "LIABILITIES AND SHAREHOLDERS’ EQUITY:", 1,
          unit=None),
    _Line("us-gaap_Liabilities", "Total liabilities", 3, base=290_000, step=1_000, kind="stock"),
    _Line("us-gaap_CommitmentsAndContingencies", "Commitments and contingencies", 3, nil=True,
          kind="stock"),
    _Line("us-gaap_RetainedEarningsAccumulatedDeficit", "Retained earnings/(Accumulated deficit)", 3,
          base=-14_000, step=3_000, kind="stock"),
    _Line("us-gaap_StockholdersEquity", "Total shareholders’ equity", 3, base=70_000, step=1_000,
          kind="stock"),
    _Line("us-gaap_LiabilitiesAndStockholdersEquity", "Total liabilities and shareholders’ equity", 2,
          base=360_000, step=2_000, kind="stock"),
)

CASHFLOW_LINES = (
    _Line(_CASH_RC, "Cash, cash equivalents, and restricted cash and cash equivalents, beginning balances",
          1, base=31_000, step=500, kind="begin"),
    _Line("us-gaap_NetCashProvidedByUsedInOperatingActivitiesContinuingOperationsAbstract",
          "Operating activities:", 1, unit=None),
    _Line("us-gaap_NetIncomeLoss", "Net income", 3, base=96_000, step=6_000),
    _Line("us-gaap_NetCashProvidedByUsedInOperatingActivities", "Cash generated by operating activities", 2,
          base=116_000, step=8_000),
    _Line("us-gaap_NetCashProvidedByUsedInInvestingActivitiesContinuingOperationsAbstract",
          "Investing activities:", 1, unit=None),
    _Line("us-gaap_PaymentsToAcquirePropertyPlantAndEquipment",
          "Payments for acquisition of property, plant and equipment", 3, base=-9_200, step=-400),
    _Line("us-gaap_NetCashProvidedByUsedInInvestingActivities",
          "Cash generated by/(used in) investing activities", 2, base=2_800, step=-4_000),
    _Line(_CASH_RC, "Cash, cash equivalents, and restricted cash and cash equivalents, ending balances",
          1, base=31_000, step=500, kind="stock"),
)


def line(lines: tuple[_Line, ...], label: str) -> _Line:
    """The face (non-dimensional) line labelled ``label``."""
    return next(ln for ln in lines if ln.label == label and ln.dimension is None)


def _value(ln: _Line, fiscal_year: int, quarter: int, months: int | None) -> float:
    if ln.unit is None or ln.nil:
        return float("nan")
    if months is None or ln.kind == "stock":
        return stock(ln, fiscal_year, quarter)
    if ln.kind == "begin":
        return stock(ln, fiscal_year - 1, 4)
    return flow(ln, fiscal_year, months)


def _statement_frame(lines: tuple[_Line, ...], periods: list[tuple[str, int, int, int | None]]) -> pd.DataFrame:
    """edgartools' detailed ``to_dataframe(include_unit=True)`` columns, in
    its order. ``periods``: ``(column, fiscal year, quarter, months)``;
    months None for an instant."""
    rows = []
    for ln in lines:
        axis, member, member_label = ln.dimension or (None, None, None)
        rows.append({
            "concept": ln.concept,
            "label": ln.label,
            "standard_concept": None,
            **{col: _value(ln, fy, q, months) for col, fy, q, months in periods},
            "unit": ln.unit,
            "level": ln.level,
            "abstract": ln.unit is None,
            "dimension": ln.dimension is not None,
            "is_breakdown": ln.dimension is not None,
            "dimension_axis": axis,
            "dimension_member": member,
            "dimension_member_label": member_label,
            "dimension_label": f"{ln.label} - {member_label}" if ln.dimension else None,
            "balance": None,
            "weight": float("nan"),
            "preferred_sign": float("nan"),
            "parent_concept": None,
            "parent_abstract_concept": None,
        })
    return pd.DataFrame(rows)


def _duration(fy: int, q: int, months: int) -> tuple[str, int, int, int]:
    suffix = "FY" if months == 12 else f"Q{q}" if months == 3 else "YTD"
    return f"{fiscal_quarter_end(fy, q).isoformat()} ({suffix})", fy, q, months


def _instant(fy: int, q: int) -> tuple[str, int, int, None]:
    return fiscal_quarter_end(fy, q).isoformat(), fy, q, None


def _usd_units() -> dict[str, dict[str, Any]]:
    return {
        "usd": {"type": "simple", "measure": "iso4217:USD"},
        "shares": {"type": "simple", "measure": "shares"},
        "usdPerShare": {"type": "divide", "numerator": ["iso4217:USD"], "denominator": ["shares"]},
        "number": {"type": "simple", "measure": "pure"},
    }


def fake_xbrl(form: str, fiscal_year: int, quarter: int) -> FakeXBRL:
    """The DEI and units of TESTCO's ``form`` for ``quarter`` of ``fiscal_year``."""
    year_end = fiscal_quarter_end(fiscal_year, 4)
    return FakeXBRL(
        entity_info={
            "entity_name": COMPANY_NAME,
            "ticker": "TSTC",
            "identifier": str(CIK),
            "document_type": form,
            "reporting_end_date": None,
            "document_period_end_date": fiscal_quarter_end(fiscal_year, quarter).isoformat(),
            "fiscal_year": str(fiscal_year),
            "fiscal_period": "FY" if quarter == 4 else f"Q{quarter}",
            "fiscal_year_end_month": year_end.month,
            "fiscal_year_end_day": year_end.day,
            "annual_report": form == "10-K",
            "quarterly_report": form == "10-Q",
            "amendment": False,
        },
        units=_usd_units(),
    )


def statement_frames(form: str, fiscal_year: int, quarter: int) -> dict[str, pd.DataFrame]:
    """TESTCO's ``income`` / ``balance`` / ``cashflow`` frames for ``form``."""
    fy, q = fiscal_year, quarter
    if form == "10-K":
        durations = [_duration(y, 4, 12) for y in (fy, fy - 1, fy - 2)]
        income, cashflow = durations, durations
        balance = [_instant(fy, 4), _instant(fy - 1, 4)]
    else:
        quarters = [_duration(fy, q, 3), _duration(fy - 1, q, 3)]
        ytd = [_duration(fy, q, 3 * q), _duration(fy - 1, q, 3 * q)] if q > 1 else []
        income, cashflow = quarters + ytd, ytd or quarters
        balance = [_instant(fy, q), _instant(fy - 1, 4)]
    return {
        "income": _statement_frame(INCOME_LINES, income),
        "balance": _statement_frame(BALANCE_LINES, balance),
        "cashflow": _statement_frame(CASHFLOW_LINES, cashflow),
    }


def tenk(
    accession: str,
    filed: str,
    risk: str,
    mda: str = "10-K MD&A text",
    *,
    conditional: bool = False,
    omit: tuple[str, ...] = (),
    balance_sheet: bool = True,
    cashflow_statement: bool = True,
) -> FakeFiling:
    """A 10-K. ``conditional=True`` adds the sections some filers lack
    (Item 1 / 1C / 3 / 7A) and XBRL income and cash-flow statements; ``omit``
    names sections the filing lacks, ``cashflow_statement=False`` drops its
    XBRL cash-flow statement. Statements cover the fiscal year the filing
    date implies (see ``reported_period``)."""
    sections = {"Item 1A": risk, "Item 7": mda}
    fy, q = reported_period("10-K", date.fromisoformat(filed))
    frames = statement_frames("10-K", fy, q)
    income = cashflow = None
    if conditional:
        sections.update({
            "Item 1": "Item 1 business text",
            "Item 1C": "Item 1C cybersecurity text",
            "Item 3": "Item 3 legal text",
            "Item 7A": "Item 7A market risk text",
        })
        income = frames["income"]
        cashflow = frames["cashflow"] if cashflow_statement else None
    for key in omit:
        sections.pop(key)
    balance = frames["balance"] if balance_sheet else None
    report = FakeReport(sections, balance, income, cashflow, fake_xbrl("10-K", fy, q))
    return FakeFiling("10-K", accession, date.fromisoformat(filed), report)


def tenq(
    accession: str,
    filed: str,
    risk: str,
    mda: str = "10-Q MD&A text",
    *,
    balance_sheet: bool = True,
    statements: bool = False,
) -> FakeFiling:
    """A 10-Q for the fiscal quarter the filing date implies (see
    ``reported_period``). ``statements=True`` adds XBRL income and cash-flow
    statements; ``balance_sheet=False`` drops its balance sheet."""
    fy, q = reported_period("10-Q", date.fromisoformat(filed))
    frames = statement_frames("10-Q", fy, q)
    balance = frames["balance"] if balance_sheet else None
    income = frames["income"] if statements else None
    cashflow = frames["cashflow"] if statements else None
    report = FakeReport({"Item 1A": risk, "Item 2": mda}, balance, income, cashflow, fake_xbrl("10-Q", fy, q))
    return FakeFiling("10-Q", accession, date.fromisoformat(filed), report)


def eightk(accession: str, filed: str, *, earnings: bool = True, item_text: str = "Item text") -> FakeFiling:
    items = {"2.02": item_text} if earnings else {"5.02": item_text}
    return FakeFiling("8-K", accession, date.fromisoformat(filed), FakeEightK(items, earnings, filed))


class FakeTwentyF:
    """edgartools ``TwentyF``: named section accessors, no ``Item X`` keys."""

    def __init__(self, risk: str, mda: str, business: str):
        self.risk_factors = risk
        self.management_discussion = mda
        self.business = business


def twentyf(accession: str, filed: str, risk: str, mda: str = "20-F MD&A text") -> FakeFiling:
    report = FakeTwentyF(risk, mda, "20-F business text")
    return FakeFiling("20-F", accession, date.fromisoformat(filed), report)


class _Filings:
    def __init__(self, filings: list[FakeFiling]):
        self._filings = filings

    def __len__(self) -> int:
        return len(self._filings)

    def latest(self, n: int = 1):
        # edgartools: a stable sort by filing date, newest first.
        return max(self._filings, key=lambda f: f.filing_date, default=None)

    def __getitem__(self, i: int) -> FakeFiling:
        """edgartools ``EntityFilings[i]``: newest first, IndexError past the end."""
        return self._filings[i]


@dataclass
class FakeEdgar:
    """In-memory EDGAR for one company. ``filings[form]`` is newest-first."""

    filings: dict[str, list[FakeFiling]] = field(default_factory=dict)
    requests: int = 0
    latency: float = 0.0  # seconds each filing-index lookup blocks for
    # ``Company(ticker)`` builds: each one downloads the submissions JSON.
    companies: int = 0
    # When set, ``Company(ticker)`` raises it (EDGAR 429 / 5xx / outage).
    outage: Exception | None = None
    # ``Company(ticker)`` builds that hit the outage (each a failed request).
    failed_companies: int = 0
    # When set, each ``Company(ticker)`` build (counted first) waits for this
    # event: a cold EDGAR load that hangs.
    gate: threading.Event | None = None
    # Newest filings (all forms) on the recent submissions page; None: all.
    recent_size: int | None = None
    # Older submissions pages one full load downloads (edgartools ``files``).
    older_pages: int = 2
    page_downloads: int = 0

    def publish(self, filing: FakeFiling) -> None:
        self.filings.setdefault(filing.form, []).insert(0, filing)

    def recent(self, filings: list[FakeFiling]) -> list[FakeFiling]:
        """The ``filings`` that are on the recent submissions page."""
        if self.recent_size is None:
            return filings
        newest = sorted(
            (f for fs in self.filings.values() for f in fs),
            key=lambda f: f.filing_date, reverse=True,
        )[: self.recent_size]
        return [f for f in filings if any(f is n for n in newest)]

    def company(self, ticker: str) -> "_FakeCompany":
        if self.outage is not None:
            self.failed_companies += 1
            raise self.outage
        self.companies += 1
        if self.gate is not None:
            self.gate.wait()
        return _FakeCompany(self, ticker)

    def install(self, monkeypatch) -> "FakeEdgar":
        from agents.sec_workflow import get_SEC_data

        monkeypatch.setattr(get_SEC_data, "Company", self.company)
        return self


class _FakeCompany:
    """edgartools ``Company``: ``latest(form)``, ``get_filings(form)``."""

    is_foreign = False

    def __init__(self, edgar: FakeEdgar, ticker: str):
        self._edgar = edgar
        self.ticker = ticker
        self.name = COMPANY_NAME
        self._loaded_all_filings = False

    def latest(self, form: str, n: int = 1):
        # edgartools: the recent page first, a full load only if it has none.
        filings = self.get_filings(form, trigger_full_load=False)
        if len(filings) < n:
            filings = self.get_filings(form, trigger_full_load=True)
        return filings.latest(n)

    def get_filings(self, form: str, trigger_full_load: bool = True, amendments: bool = True, **_kwargs):
        self._edgar.requests += 1
        if self._edgar.latency:
            time.sleep(self._edgar.latency)
        if trigger_full_load and not self._loaded_all_filings:
            self._edgar.page_downloads += self._edgar.older_pages
            self._loaded_all_filings = True
        # edgartools ``filter_by_form``: ``form`` plus ``form/A`` with
        # amendments, else the form with any "/A" stripped.
        forms = [form, f"{form}/A"] if amendments else [form.replace("/A", "")]
        filings = [f for name in forms for f in self._edgar.filings.get(name, [])]
        if sum(name in self._edgar.filings for name in forms) > 1:
            filings.sort(key=lambda f: f.filing_date, reverse=True)
        if not self._loaded_all_filings:
            filings = self._edgar.recent(filings)
        return _Filings(filings)


# ── LLM boundary ─────────────────────────────────────────────────────────────


# Each analysis schema's field that no other schema has → a valid answer
# (``n`` numbers the call, so tests can tell answers apart).
_ANSWERS: dict[str, Any] = {
    '"key_risks"': lambda n: RiskFactorAnalysis(
        summary=f"risk analysis #{n}", key_risks=["Supply chain"],
        risk_categories={"operational": ["Supply chain"]}, sentiment_score=-2.0,
        sentiment_analysis="Moderate risk.", form_type="10-K",
    ),
    '"future_outlook"': lambda n: MDnAAnalysis(
        summary=f"mda analysis #{n}", key_points=["Growth"], financial_highlights=["Revenue up"],
        future_outlook="Positive.", sentiment_score=5.0, sentiment_analysis="Upbeat.",
        form_type="10-K",
    ),
    '"liquidity_analysis"': lambda n: BalanceSheetAnalysis(
        summary=f"balance analysis #{n}", key_metrics=["Assets $352B"],
        liquidity_analysis="Strong.", solvency_analysis="Low leverage.",
        growth_trends="Steady.", financial_highlights=["Cash $60B"], red_flags=[],
    ),
    '"beats_misses"': lambda n: EarningsAnalysis(
        summary=f"earnings analysis #{n}", key_metrics=["EPS $2.40"], beats_misses=["Beat"],
        sentiment_score=6.0, sentiment_analysis="Strong quarter.",
    ),
    '"impact_assessment"': lambda n: MaterialEventAnalysis(
        summary=f"event analysis #{n}", event_type="leadership_change", key_points=["CEO change"],
        impact_assessment="Short-term volatility.", sentiment_score=-1.0,
        sentiment_analysis="Mildly negative.",
    ),
    '"business_segments"': lambda n: BusinessOverviewAnalysis(
        summary=f"business analysis #{n}", business_segments=["Devices"],
        key_products_services=["Phones"], competitive_position="Strong brand.",
        sentiment_score=4.0, sentiment_analysis="Solid.",
    ),
    '"governance_overview"': lambda n: CybersecurityAnalysis(
        summary=f"cybersecurity analysis #{n}", governance_overview="Board audit committee.",
        key_disclosures=["NIST CSF"], red_flags=[], sentiment_score=2.0,
        sentiment_analysis="Adequate.",
    ),
    '"key_cases"': lambda n: LegalProceedingsAnalysis(
        summary=f"legal analysis #{n}", key_cases=["Antitrust suit"], red_flags=[],
        overall_risk="Moderate.", sentiment_score=-1.0, sentiment_analysis="Manageable.",
    ),
    '"key_exposures"': lambda n: MarketRiskAnalysis(
        summary=f"market risk analysis #{n}", key_exposures=["FX"],
        risk_assessment="Hedged.", red_flags=[], sentiment_score=0.0,
        sentiment_analysis="Neutral.",
    ),
    '"revenue_analysis"': lambda n: IncomeStatementAnalysis(
        summary=f"income statement analysis #{n}", key_metrics=["Revenue $400B"],
        revenue_analysis="Growing.", profitability_analysis="Stable margins.", red_flags=[],
        outlook="Positive.", sentiment_score=5.0, sentiment_analysis="Healthy.",
    ),
    '"operating_cash_flow_analysis"': lambda n: CashFlowAnalysis(
        summary=f"cash flow analysis #{n}", key_metrics=["FCF $100B"],
        operating_cash_flow_analysis="Strong.", free_cash_flow_analysis="Rising.",
        red_flags=[], outlook="Flexible.", sentiment_score=5.0, sentiment_analysis="Healthy.",
    ),
}


def _response_for(prompt: str, n: int) -> str:
    """A valid structured answer for whichever analysis the prompt asks for
    (picked by the schema field names in the format instructions)."""
    for marker, answer in _ANSWERS.items():
        if marker in prompt:
            return answer(n).model_dump_json()
    raise AssertionError("fake LLM got a prompt for an analysis it can't answer")


class CountingChatModel(BaseChatModel):
    """Answers SEC analysis prompts and records every prompt it was sent.

    Async only: a sync ``invoke`` means an SEC analysis skipped ``ainvoke``
    (and with it the chat run's callbacks), which these tests treat as a bug.
    """

    prompts: list[str] = Field(default_factory=list)
    delay: float = 0.0
    in_flight: int = 0
    peak_in_flight: int = 0  # most calls ever awaiting an answer at once

    @property
    def _llm_type(self) -> str:
        return "counting-fake"

    @property
    def calls(self) -> int:
        return len(self.prompts)

    @property
    def analyses(self) -> list[str]:
        """The analysis each prompt asked for, named by its schema's
        distinguishing field (e.g. "key_risks" for risk factors)."""
        return [
            next((m.strip('"') for m in _ANSWERS if m in p), "unknown") for p in self.prompts
        ]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise AssertionError("SEC analyses must call the LLM via ainvoke")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        self.prompts.append(prompt)
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1
        message = AIMessage(content=_response_for(prompt, len(self.prompts)))
        return ChatResult(generations=[ChatGeneration(message=message)])
