"""Known-answer benchmark questions (#60): `expected` figures are resolved from
XBRL at run time and scored by the deterministic figure checker.

Facts come from TESTCO in tests/sec_fakes.py (the in-memory EDGAR): its latest
10-K covers FY2025 with net sales $420.0B, net income $102.0B and total assets
$368.0B. No LLM runs; the agent is a scripted ReAct graph that returns a canned
answer, as in test_runner.py.
"""

import json

import pytest
from pydantic import ValidationError

from agents.sec_workflow.statement_facts import filing_facts
from agents.verification.figures import company_names
from evals.benchmark.architectures import ARCHITECTURES
from evals.benchmark.common import resolve_model
from evals.benchmark.known_answers import figures_tally, score_answer
from evals.benchmark.questions import CATEGORIES, Expected, Question, load_questions, question_set_hash
from evals.benchmark.report import render_report
from evals.benchmark.runner import run_benchmark
from evals.benchmark.runs import QUESTIONS_DIR, load_run
from evals.benchmark.schemas import QuestionResult
from evals.benchmark.summary import build_summary, summary_text
from tests.benchmark.helpers import FakeAgent, pdf_text_blob, write_run
from tests.sec_fakes import COMPANY_NAME, FakeEdgar, tenk, tenq

pytestmark = pytest.mark.eval_unit

TICKER = "TSTC"
K1, Q3 = "0000320193-25-000101", "0000320193-26-000111"

# Revenue right, net income wrong (filing: $102.0B), total assets never stated.
ANSWER = "In fiscal 2025, net sales were $420.0 billion and net income was $110.0 billion."


def _expected(concept: str, period: str = "latest_fy", form: str = "10-K") -> dict:
    return {"concept": concept, "fiscal_period": period, "form": form}


KNOWN = [_expected("revenue"), _expected("net_income"), _expected("total_assets")]


def _question(expected: list[dict], qid: str = "known") -> Question:
    return Question(
        id=qid, ticker=TICKER, category="filing_lookup", question="How did TESTCO do?", expected=expected,
    )


@pytest.fixture
def edgar(monkeypatch) -> FakeEdgar:
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2025-11-01", "risk", conditional=True))
    fake.publish(tenq(Q3, "2026-08-01", "risk", statements=True))
    return fake.install(monkeypatch)


@pytest.fixture
def fake_arch(monkeypatch):
    async def build(ticker: str, model_id: str):
        return FakeAgent(ANSWER)

    monkeypatch.setitem(ARCHITECTURES, "fake", build)
    return "fake"


async def _run(fake_arch, tmp_path, questions, name="run"):
    out = tmp_path / name
    await run_benchmark(fake_arch, resolve_model(None), questions, out, progress=lambda _m: None)
    return load_run(out)


# ── `expected` validation ────────────────────────────────────────────────────


class TestExpectedValidation:
    @pytest.mark.parametrize("concept", ["revenue", "total_assets", "free_cash_flow", "us-gaap_Assets"])
    def test_accepts_checker_keys_and_xbrl_concept_names(self, concept):
        assert Expected(concept=concept, fiscal_period="FY2025", form="10-K").concept == concept

    @pytest.mark.parametrize("concept", ["", "Revenue", "ebitda", "us-gaap:Assets", "us-gaap_", "a b"])
    def test_rejects_an_unknown_concept(self, concept):
        with pytest.raises(ValidationError, match="concept"):
            Expected(concept=concept, fiscal_period="FY2025", form="10-K")

    @pytest.mark.parametrize("period", ["2025", "FY25", "fy2025", "latest_q", "Q3 FY2025", "FY2025 "])
    def test_rejects_a_fiscal_period_that_is_not_latest_fy_or_a_fiscal_year(self, period):
        with pytest.raises(ValidationError, match="fiscal_period"):
            Expected(concept="revenue", fiscal_period=period, form="10-K")

    def test_rejects_an_unknown_form_and_extra_keys(self):
        with pytest.raises(ValidationError, match="form"):
            Expected(concept="revenue", fiscal_period="FY2025", form="8-K")
        with pytest.raises(ValidationError, match="value"):
            Expected(concept="revenue", fiscal_period="FY2025", form="10-K", value=1.0)

    def test_a_question_cannot_list_the_same_figure_twice(self):
        with pytest.raises(ValidationError, match="twice"):
            _question([_expected("revenue"), _expected("revenue")])

    def test_expected_defaults_to_none_and_changes_the_question_set_hash(self):
        plain = Question(id="q", ticker="AAPL", category="technicals", question="Q?")
        assert plain.expected == []
        assert question_set_hash([plain]) != question_set_hash([_question(KNOWN)])

    def test_loads_from_yaml(self, tmp_path):
        path = tmp_path / "q.yaml"
        path.write_text(
            "- id: q1\n  ticker: AAPL\n  category: filing_lookup\n  question: Revenue?\n"
            "  expected:\n    - {concept: revenue, fiscal_period: latest_fy, form: 10-K}\n",
            encoding="utf-8",
        )
        [q] = load_questions(path)
        assert q.expected == [Expected(concept="revenue", fiscal_period="latest_fy", form="10-K")]

    def test_the_shipped_question_set_has_known_answers_across_statements(self):
        known = [q for q in load_questions() if q.expected]
        concepts = {e.concept for q in known for e in q.expected}

        assert len(known) >= 4
        assert {"revenue", "net_income", "operating_cash_flow", "total_assets"} <= concepts
        assert {q.ticker for q in known} <= {"AAPL", "NVDA", "JPM"}
        assert all(q.category in CATEGORIES for q in known)
        # A bank reports no cost-of-sales style lines; it is asked only for lines it has.
        assert {e.concept for q in known if q.ticker == "JPM" for e in q.expected} <= {
            "net_income", "total_assets",
        }


# ── resolve, check, record ───────────────────────────────────────────────────


class TestScoring:
    def test_one_correct_one_wrong_one_missing(self, edgar):
        facts = filing_facts(TICKER)
        expected = [Expected(**e) for e in KNOWN]

        correct, wrong, missing = score_answer(ANSWER, expected, facts)

        assert (correct.status, correct.resolved_period) == ("correct", "FY2025")
        assert [(c["status"], c["text"], c["filing_value"]) for c in correct.checks] == [
            ("verified", "$420.0 billion", 420e9)
        ]
        assert (wrong.status, wrong.resolved_period) == ("wrong", "FY2025")
        assert [(c["status"], c["text"], c["filing_value"]) for c in wrong.checks] == [
            ("mismatch", "$110.0 billion", 102e9)
        ]
        assert (missing.status, missing.resolved_period, missing.checks) == ("missing", "FY2025", [])

    def test_a_fixed_fiscal_year_is_looked_up_as_named(self, edgar):
        facts = filing_facts(TICKER)

        [fy2024, fy2025] = score_answer(
            "Net sales were $420.0 billion in FY2025.",
            [Expected(**_expected("revenue", "FY2024")), Expected(**_expected("revenue", "FY2025"))],
            facts,
        )

        assert (fy2024.status, fy2024.resolved_period) == ("missing", "FY2024")
        assert (fy2025.status, fy2025.resolved_period) == ("correct", "FY2025")

    def test_a_concept_name_works_like_its_key(self, edgar):
        [outcome] = score_answer(
            ANSWER, [Expected(**_expected("us-gaap_NetIncomeLoss"))], filing_facts(TICKER)
        )

        assert outcome.status == "wrong"

    def test_a_period_the_filing_does_not_cover_is_unresolved_not_missing(self, edgar):
        facts = filing_facts(TICKER)

        [outcome] = score_answer(ANSWER, [Expected(**_expected("revenue", "FY2019"))], facts)

        assert (outcome.status, outcome.resolved_period) == ("unresolved", None)

    def test_a_concept_the_filing_does_not_report_is_unresolved(self, edgar):
        [outcome] = score_answer(
            ANSWER, [Expected(**_expected("us-gaap_NoSuchLine"))], filing_facts(TICKER)
        )

        assert outcome.status == "unresolved"

    def test_expected_is_checked_against_its_own_form_only(self, edgar):
        # TESTCO's 10-Q covers Q3 FY2026 only: it reports no fiscal year of revenue, so the 10-K's
        # FY2025 net sales, stated correctly, don't satisfy a 10-Q expectation.
        facts = filing_facts(TICKER)

        [outcome] = score_answer(ANSWER, [Expected(**_expected("revenue", "latest_fy", "10-Q"))], facts)

        assert (outcome.form, outcome.status, outcome.checks) == ("10-Q", "unresolved", [])

    def test_no_answer_scores_every_resolvable_figure_missing(self, edgar):
        outcomes = score_answer(None, [Expected(**e) for e in KNOWN], filing_facts(TICKER))

        assert [o.status for o in outcomes] == ["missing"] * 3

    def test_the_companys_own_name_as_subject_is_scored(self, edgar):
        # The checker reads any other proper noun as a different company, so
        # the scorer must pass the company's names or this scores "missing".
        answer = "TESTCO reported net sales of $420.0 billion in fiscal 2025."
        expected = [Expected(**_expected("revenue"))]

        [unnamed] = score_answer(answer, expected, filing_facts(TICKER))
        [named] = score_answer(answer, expected, filing_facts(TICKER), company_names(TICKER, COMPANY_NAME))

        assert (unnamed.status, named.status) == ("missing", "correct")

    def test_a_figure_stated_both_ways_is_wrong(self, edgar):
        answer = "Net sales were $420.0 billion in fiscal 2025. Net sales in fiscal 2025 were $380.0 billion."

        [outcome] = score_answer(answer, [Expected(**_expected("revenue"))], filing_facts(TICKER))

        assert outcome.status == "wrong"


class TestRunRecordsFigures:
    async def test_the_runner_records_each_figure_beside_the_answer(self, edgar, fake_arch, tmp_path):
        run = await _run(fake_arch, tmp_path, [_question(KNOWN)])

        result = run.questions["known"]
        assert result.status == "ok" and result.answer == ANSWER
        assert [(f.concept, f.status) for f in result.figures] == [
            ("revenue", "correct"), ("net_income", "wrong"), ("total_assets", "missing"),
        ]
        # On disk as plain JSON, checks included.
        stored = json.loads((tmp_path / "run" / QUESTIONS_DIR / "known.json").read_text())
        assert stored["figures"][1]["checks"][0]["filing_value"] == 102e9
        assert stored["errors"] == []

    async def test_a_question_without_expected_never_loads_filing_facts(self, edgar, fake_arch, tmp_path):
        run = await _run(fake_arch, tmp_path, [_question([], "plain")])

        assert run.questions["plain"].figures is None
        assert edgar.companies == 0

    async def test_an_edgar_outage_keeps_the_answer_and_marks_figures_unresolved(
        self, monkeypatch, fake_arch, tmp_path
    ):
        FakeEdgar(outage=RuntimeError("EDGAR returned 503")).install(monkeypatch)

        run = await _run(fake_arch, tmp_path, [_question(KNOWN)])

        result = run.questions["known"]
        assert (result.status, result.answer) == ("ok", ANSWER)
        assert [f.status for f in result.figures] == ["unresolved"] * 3
        assert any("known-answer scoring skipped" in e and "503" in e for e in result.errors)

    async def test_a_failed_question_has_no_answer_for_its_figures(self, edgar, monkeypatch, tmp_path):
        async def build(ticker: str, model_id: str):
            raise RuntimeError("cannot build agent")

        monkeypatch.setitem(ARCHITECTURES, "broken", build)

        run = await _run("broken", tmp_path, [_question(KNOWN)])

        result = run.questions["known"]
        assert result.status == "failed" and result.answer is None
        assert [f.status for f in result.figures] == ["missing"] * 3


# ── report ───────────────────────────────────────────────────────────────────


class TestReport:
    def _results(self, *statuses: str) -> list[QuestionResult]:
        figures = [
            {"concept": "revenue", "fiscal_period": "latest_fy", "form": "10-K", "status": s}
            for s in statuses
        ]
        return [QuestionResult(id="q", ticker="X", category="c", question="?", status="ok", figures=figures)]

    def test_the_tally_counts_each_status(self):
        tally = figures_tally(self._results(*["correct"] * 7, "wrong", "missing"))

        assert tally["text"] == "7/9 correct, 1 wrong, 1 missing"
        assert (tally["expected"], tally["correct"], tally["wrong"], tally["missing"]) == (9, 7, 1, 1)

    def test_unresolved_figures_are_named_when_there_are_any(self):
        text = figures_tally(self._results("correct", "unresolved"))["text"]

        assert text == "1/2 correct, 0 wrong, 0 missing, 1 unresolved"

    def test_no_expected_figures_means_no_tally(self):
        assert figures_tally([QuestionResult(id="q", ticker="X", category="c", question="?", status="ok")]) is None

    async def test_summary_text_and_pdf_carry_the_line(self, edgar, fake_arch, tmp_path):
        run = await _run(fake_arch, tmp_path, [_question(KNOWN)])

        summary = build_summary([run])

        assert summary["runs"][0]["figures_correct"]["text"] == "1/3 correct, 1 wrong, 1 missing"
        assert "figures_correct 1/3 correct, 1 wrong, 1 missing" in summary_text(summary)
        pdf = pdf_text_blob(render_report([run], None, summary))
        assert "1/3 correct, 1 wrong, 1 missing" in pdf
        assert "net_income FY2025 (10-K): wrong (answer said $110.0 billion, filing has 102,000,000,000)" in pdf

    async def test_an_old_run_without_these_fields_loads_and_reports(self, tmp_path):
        run_dir = write_run(tmp_path, "old")
        for path in (run_dir / QUESTIONS_DIR).glob("*.json"):
            data = json.loads(path.read_text())
            data.pop("figures", None)  # files written before the field existed
            path.write_text(json.dumps(data))

        run = load_run(run_dir)
        summary = build_summary([run])

        assert all(r.figures is None for r in run.questions.values())
        assert summary["runs"][0]["figures_correct"] is None
        assert "figures_correct" not in summary_text(summary)
        assert render_report([run], None, summary).startswith(b"%PDF")
