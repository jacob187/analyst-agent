"""Face-statement XBRL facts per filing (``agents.sec_workflow.statement_facts``).

The real ``SECDataRetrieval`` runs over the in-memory EDGAR in
tests/sec_fakes.py, whose statements are shaped like edgartools 5.61.1's
``to_dataframe`` output. TESTCO's fiscal year ends in late September.
"""

from datetime import date

import pandas as pd
import pytest

from agents.sec_workflow.statement_facts import (
    StatementFact,
    face_statement,
    facts_from_statement,
    filing_facts,
    fiscal_period_labels,
)
from tests.sec_fakes import (
    BALANCE_LINES,
    CASHFLOW_LINES,
    INCOME_LINES,
    FakeEdgar,
    flow,
    line,
    stock,
    tenk,
    tenq,
)

TICKER = "TSTC"
K1, K2 = "0000320193-25-000101", "0000320193-26-000102"
Q3 = "0000320193-26-000111"
REVENUE = "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax"
CASH_RC = "us-gaap_CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"


def _tenk(accession=K1, filed="2025-11-01", **kwargs):
    return tenk(accession, filed, "risk", conditional=True, **kwargs)


def _tenq(accession=Q3, filed="2026-08-01", **kwargs):
    return tenq(accession, filed, "risk", statements=True, **kwargs)


@pytest.fixture
def edgar(monkeypatch):
    fake = FakeEdgar()
    fake.publish(_tenk())
    fake.publish(_tenq())
    return fake.install(monkeypatch)


def _fact(facts, concept, fiscal_period, form=None) -> StatementFact:
    [match] = [
        f for f in facts
        if f.concept == concept and f.fiscal_period == fiscal_period and form in (None, f.form)
    ]
    return match


def _face(filing, statement: str) -> pd.DataFrame:
    financials = filing.report.financials
    accessor = {"income": "income_statement", "balance": "balance_sheet", "cashflow": "cash_flow_statement"}
    return face_statement(getattr(financials, accessor[statement])())


def _labels(filing, statement: str) -> dict[str, str]:
    info = filing.report.financials.xb.entity_info
    return fiscal_period_labels(
        _face(filing, statement).columns,
        statement=statement,
        fiscal_year=info["fiscal_year"],
        fiscal_period=info["fiscal_period"],
        period_end=info["document_period_end_date"],
    )


# ── face_statement ───────────────────────────────────────────────────────────


def test_face_statement_keeps_only_valued_face_lines():
    stmt = _tenk().report.financials.balance_sheet()
    detailed = stmt.to_dataframe()

    face = face_statement(stmt)

    assert detailed["abstract"].any() and detailed["dimension"].any()
    assert not face["abstract"].any()
    assert not face["dimension"].any()
    expected = [ln.label for ln in BALANCE_LINES if ln.unit is not None and ln.dimension is None]
    assert face["label"].tolist() == expected
    assert "unit" in face.columns


class _IgnoresView:
    """A statement whose summary view still carries dimensional rows."""

    def __init__(self, frame):
        self._frame = frame

    def to_dataframe(self, **_kwargs):
        return self._frame


def test_face_statement_drops_dimensional_rows_the_view_left_in():
    detailed = _tenk().report.financials.income_statement().to_dataframe(include_unit=True)

    face = face_statement(_IgnoresView(detailed))

    assert not face["dimension"].any()
    assert face["label"].tolist().count("Net sales") == 1
    assert "Products" not in face["label"].tolist()


def test_face_statement_of_an_empty_statement_is_empty():
    assert face_statement(_IgnoresView(pd.DataFrame())).empty


# ── values: units and sign ───────────────────────────────────────────────────


def test_values_are_in_dollars_with_the_sign_as_presented(edgar):
    facts = filing_facts(TICKER)

    assert _fact(facts, REVENUE, "FY2025").value == 420_000_000_000.0
    assert _fact(facts, "us-gaap_NonoperatingIncomeExpense", "FY2023").value == -800_000_000.0
    capex = _fact(facts, "us-gaap_PaymentsToAcquirePropertyPlantAndEquipment", "FY2025")
    assert capex.value == flow(line(CASHFLOW_LINES, capex.label), 2025, 12) < 0
    assert _fact(facts, "us-gaap_EarningsPerShareDiluted", "FY2025").value == pytest.approx(6.60)


def test_facts_carry_statement_label_period_and_filing(edgar):
    facts = filing_facts(TICKER)

    revenue = _fact(facts, REVENUE, "Q3 FY2026")
    assert revenue == StatementFact(
        statement="income", concept=REVENUE, label="Net sales", period_end=date(2026, 6, 27),
        fiscal_period="Q3 FY2026", value=flow(line(INCOME_LINES, "Net sales"), 2026, 3),
        form="10-Q", accession=Q3,
    )
    assets = _fact(facts, "us-gaap_Assets", "FY2025", form="10-K")
    assert (assets.statement, assets.period_end, assets.accession) == ("balance", date(2025, 9, 27), K1)
    assert assets.value == stock(line(BALANCE_LINES, "Total assets"), 2025, 4)


def test_segment_and_vie_rows_are_not_facts(edgar):
    facts = filing_facts(TICKER)

    assert {f.label for f in facts if f.concept == REVENUE} == {"Net sales"}
    assets = [f for f in facts if f.concept == "us-gaap_Assets" and f.fiscal_period == "FY2025"]
    assert [f.value for f in assets] == [stock(line(BALANCE_LINES, "Total assets"), 2025, 4)] * 2  # 10-K, 10-Q


def test_cash_roll_forward_keeps_the_ending_balance(edgar):
    facts = filing_facts(TICKER)

    [cash] = [f for f in facts if f.concept == CASH_RC and f.fiscal_period == "FY2025"]
    assert cash.label.endswith("ending balances")
    assert cash.value == stock(line(CASHFLOW_LINES, cash.label), 2025, 4)


# ── fiscal-period labels ─────────────────────────────────────────────────────


def test_tenk_periods_are_fiscal_years_not_calendar_years():
    filing = _tenk(filed="2025-11-01")  # FY2025 ended 2025-09-27

    assert _labels(filing, "income") == {
        "2025-09-27 (FY)": "FY2025", "2024-09-28 (FY)": "FY2024", "2023-09-30 (FY)": "FY2023",
    }
    assert _labels(filing, "balance") == {"2025-09-27": "FY2025", "2024-09-28": "FY2024"}


def test_tenq_periods_are_quarter_year_to_date_and_prior_year_end():
    filing = _tenq(filed="2026-08-01")  # Q3 FY2026 ended 2026-06-27

    assert _labels(filing, "income") == {
        "2026-06-27 (Q3)": "Q3 FY2026", "2025-06-28 (Q3)": "Q3 FY2025",
        "2026-06-27 (YTD)": "9M FY2026", "2025-06-28 (YTD)": "9M FY2025",
    }
    assert _labels(filing, "cashflow") == {"2026-06-27 (YTD)": "9M FY2026", "2025-06-28 (YTD)": "9M FY2025"}
    assert _labels(filing, "balance") == {"2026-06-27": "Q3 FY2026", "2025-09-27": "FY2025"}


def test_a_december_quarter_belongs_to_the_next_fiscal_year():
    filing = _tenq(filed="2026-02-01")  # Q1 FY2026 ended 2025-12-27

    assert _labels(filing, "income") == {"2025-12-27 (Q1)": "Q1 FY2026", "2024-12-28 (Q1)": "Q1 FY2025"}
    assert _labels(filing, "balance") == {"2025-12-27": "Q1 FY2026", "2025-09-27": "FY2025"}


def test_labels_follow_the_filings_dei_not_edgartools_quarter_guess():
    # edgartools without a fiscal year end month calls a June quarter Q2.
    labels = fiscal_period_labels(
        ["2026-06-27 (Q2)"], statement="income", fiscal_year="2026", fiscal_period="Q3",
        period_end="2026-06-27",
    )
    assert labels == {"2026-06-27 (Q2)": "Q3 FY2026"}


@pytest.mark.parametrize("dei", [
    {"fiscal_year": None, "fiscal_period": "FY", "period_end": "2025-09-27"},
    {"fiscal_year": "2025", "fiscal_period": None, "period_end": "2025-09-27"},
    {"fiscal_year": "2025", "fiscal_period": "H1", "period_end": "2025-09-27"},
    {"fiscal_year": "2025", "fiscal_period": "FY", "period_end": None},
])
def test_no_labels_without_the_filings_fiscal_metadata(dei):
    columns = ["2025-09-27 (FY)", "2025-09-27 (Q4)"]
    assert fiscal_period_labels(columns, statement="income", **dei) == {}


def test_columns_that_are_not_a_fiscal_period_get_no_label():
    labels = fiscal_period_labels(
        ["2025-09-27 (FY)", "2025-08-01 (Q3)", "2025-09-27", "2025-06-28 (FY)", "concept"],
        statement="income", fiscal_year="2025", fiscal_period="FY", period_end="2025-09-27",
    )
    # Off a quarter end; an instant on an income statement; a "year" ending mid-year.
    assert labels == {"2025-09-27 (FY)": "FY2025"}


# ── skipped cells ────────────────────────────────────────────────────────────


def test_share_counts_and_empty_lines_are_not_facts(edgar):
    concepts = {f.concept for f in filing_facts(TICKER)}

    assert "us-gaap_WeightedAverageNumberOfDilutedSharesOutstanding" not in concepts
    assert "us-gaap_CommitmentsAndContingencies" not in concepts
    assert "us-gaap_EarningsPerShareDiluted" in concepts


def test_null_and_non_numeric_cells_are_skipped():
    filing = _tenk()
    face = _face(filing, "income")
    face["2025-09-27 (FY)"] = face["2025-09-27 (FY)"].astype(object)
    face.loc[face["label"] == "Net sales", "2025-09-27 (FY)"] = "—"
    face.loc[face["label"] == "Net income", "2024-09-28 (FY)"] = None

    facts = facts_from_statement(
        face, statement="income", form="10-K", accession=K1, fiscal_periods=_labels(filing, "income"),
    )

    revenue = {f.fiscal_period for f in facts if f.concept == REVENUE}
    net_income = {f.fiscal_period for f in facts if f.concept == "us-gaap_NetIncomeLoss"}
    assert revenue == {"FY2024", "FY2023"}
    assert net_income == {"FY2025", "FY2023"}


def test_non_usd_rows_are_skipped():
    filing = _tenk()
    face = _face(filing, "income")
    face["unit"] = face["unit"].replace({"usd": "eur", "usdPerShare": "eurPerShare"})

    facts = facts_from_statement(
        face, statement="income", form="10-K", accession=K1, fiscal_periods=_labels(filing, "income"),
    )
    assert facts == []


def test_a_frame_without_units_has_no_facts():
    filing = _tenk()
    face = _face(filing, "income").drop(columns="unit")

    assert facts_from_statement(
        face, statement="income", form="10-K", accession=K1, fiscal_periods=_labels(filing, "income"),
    ) == []


def test_a_filing_whose_monetary_unit_is_not_usd_has_no_facts(monkeypatch):
    # edgartools names a "U-Monetary" unit column "usd" whatever its currency.
    filing = _tenk()
    filing.report.financials.xb.units = {
        "U-Monetary": {"type": "simple", "measure": "iso4217:EUR"},
        "U-Shares": {"type": "simple", "measure": "shares"},
    }
    FakeEdgar(filings={"10-K": [filing]}).install(monkeypatch)

    assert filing_facts(TICKER) == []


# ── filing_facts: forms, memo, failures ──────────────────────────────────────


def test_reads_the_latest_10k_and_10q(edgar):
    facts = filing_facts(TICKER)

    assert {(f.form, f.accession) for f in facts} == {("10-K", K1), ("10-Q", Q3)}
    assert {f.statement for f in facts if f.form == "10-Q"} == {"income", "balance", "cashflow"}
    assert {f.fiscal_period for f in facts if f.form == "10-K" and f.statement == "income"} == {
        "FY2025", "FY2024", "FY2023",
    }


def test_forms_selects_which_filings_are_read(edgar):
    assert {f.form for f in filing_facts(TICKER, forms=("10-K",))} == {"10-K"}


def test_second_call_loads_no_statements(edgar):
    first = filing_facts(TICKER)
    filings = [edgar.filings["10-K"][0], edgar.filings["10-Q"][0]]
    loads = [sum(f.report.financials.loads.values()) for f in filings]
    objs = [f.obj_calls for f in filings]

    second = filing_facts(TICKER)

    assert second == first
    assert [sum(f.report.financials.loads.values()) for f in filings] == loads
    assert [f.obj_calls for f in filings] == objs
    assert all(f.report.parses == 0 for f in filings)  # no document parse for XBRL


def test_a_newer_filing_is_read_after_a_refresh(edgar):
    from agents.sec_workflow.analysis_cache import get_retriever

    filing_facts(TICKER)
    edgar.publish(_tenk(K2, filed="2026-11-01"))
    get_retriever(TICKER).refresh_latest_filings(["10-K"])

    facts = filing_facts(TICKER, forms=("10-K",))

    assert {f.accession for f in facts} == {K2}
    assert _fact(facts, REVENUE, "FY2026").value == flow(line(INCOME_LINES, "Net sales"), 2026, 12)


def test_missing_10q_contributes_nothing(monkeypatch):
    FakeEdgar(filings={"10-K": [_tenk()]}).install(monkeypatch)

    facts = filing_facts(TICKER)

    assert facts and {f.form for f in facts} == {"10-K"}


def test_missing_statements_contribute_nothing(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", "risk"))  # balance sheet only
    fake.publish(tenq(Q3, "2026-08-01", "risk", balance_sheet=False))  # no statements
    fake.install(monkeypatch)

    facts = filing_facts(TICKER)

    assert {(f.form, f.statement) for f in facts} == {("10-K", "balance")}


def test_a_filing_without_xbrl_contributes_nothing(monkeypatch):
    filing = _tenk()
    filing.report.financials.xb = None
    FakeEdgar(filings={"10-K": [filing], "10-Q": [_tenq()]}).install(monkeypatch)

    assert {f.form for f in filing_facts(TICKER)} == {"10-Q"}


def test_a_statement_that_fails_to_load_is_retried_next_call(edgar):
    financials = edgar.filings["10-Q"][0].report.financials
    financials.failures["income_statement"] = 1

    first = filing_facts(TICKER)
    second = filing_facts(TICKER)

    assert {f.statement for f in first if f.form == "10-Q"} == {"balance", "cashflow"}
    assert {f.statement for f in second if f.form == "10-Q"} == {"income", "balance", "cashflow"}
    assert financials.loads["income_statement"] == 2
    third_loads = sum(financials.loads.values())
    filing_facts(TICKER)
    assert sum(financials.loads.values()) == third_loads  # the complete read is memoized


# ── live EDGAR ───────────────────────────────────────────────────────────────


@pytest.mark.network
def test_live_aapl_face_statements():
    facts = filing_facts("AAPL")

    assert {f.form for f in facts} == {"10-K", "10-Q"}
    tenk_facts = [f for f in facts if f.form == "10-K"]
    latest_fy = max(f.fiscal_period for f in tenk_facts if f.statement == "income")
    revenue = [f for f in tenk_facts if f.concept == REVENUE and f.fiscal_period == latest_fy]
    assert len(revenue) == 1
    assert 300e9 < revenue[0].value < 700e9

    from agents.sec_workflow.analysis_cache import get_retriever

    financials = get_retriever("AAPL").get_tenk().financials
    for accessor in ("income_statement", "balance_sheet", "cash_flow_statement"):
        face = face_statement(getattr(financials, accessor)())
        assert not face.empty
        assert not face["dimension"].any()
        assert not face["abstract"].any()
    assert len(face_statement(financials.balance_sheet())) < 45
