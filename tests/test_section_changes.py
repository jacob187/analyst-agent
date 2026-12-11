"""What changed in a filing section since the previous filing of the same form.

``section_changes`` runs on fixture texts; ``filing_changes`` runs the real
``SECDataRetrieval`` over the in-memory EDGAR in tests/sec_fakes.py.
"""

import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agents.sec_workflow import analysis_cache
from agents.sec_workflow import section_changes as section_changes_module
from agents.sec_workflow.section_changes import (
    SECTION_CHANGE_ITEMS,
    Modified,
    SectionChanges,
    filing_changes,
    format_changes,
    section_changes,
)
from tests.sec_fakes import FakeEdgar, tenk, tenq

TICKER = "TSTC"
K1, K2, K3 = "0000320193-24-000101", "0000320193-25-000102", "0000320193-26-000103"
Q1, Q2 = "0000320193-26-000111", "0000320193-26-000222"

SUPPLY = (
    "We depend on a limited number of suppliers in Asia for components used in our "
    "products, and a disruption at any of them could delay shipments and reduce net sales."
)
FX = (
    "Our international operations expose us to fluctuations in foreign currency exchange "
    "rates, which could reduce reported revenue and gross margin."
)
DEBT = (
    "As of fiscal year end we had $1.2 billion of term debt outstanding, which bears "
    "interest at floating rates and matures between 2027 and 2031."
)
DEBT_EDITED = DEBT.replace("$1.2 billion", "$1.4 billion")
CYBER = (
    "Cyberattacks on our systems or those of our vendors could expose customer data and "
    "result in litigation, regulatory penalties and harm to our reputation."
)
AI_REG = (
    "New rules governing artificial intelligence in the European Union may require us to "
    "change how our assistant features are trained, disclosed and offered to users."
)
TARIFFS = (
    "Tariffs announced this year on imported semiconductors raise our unit costs and "
    "may force price increases that lower demand."
)


def _text(*paragraphs: str) -> str:
    return "\n\n".join(paragraphs)


# ── AC1: added / removed / modified; layout noise is no change ───────────────


def test_whitespace_case_page_numbers_and_order_are_no_change():
    previous = _text(SUPPLY, "12", FX, "Page 13", DEBT, "- 14 -", CYBER, "iv")
    current = "\n\n".join([
        CYBER.upper(),
        "  " + DEBT.replace(" ", "   ") + "  ",
        "Page 21 of 80",
        FX.replace(", ", ",\n"),  # reflowed across lines
        "xii",
        SUPPLY.lower(),
        "22",
    ])

    assert section_changes(current, previous) == SectionChanges(added=[], removed=[], modified=[])


def test_reports_added_removed_and_modified_passages():
    previous = _text(SUPPLY, FX, DEBT, CYBER)
    current = _text(SUPPLY, DEBT_EDITED, AI_REG, CYBER)

    changes = section_changes(current, previous)

    assert changes.added == [AI_REG]
    assert changes.removed == [FX]
    assert [(m.old, m.new) for m in changes.modified] == [(DEBT, DEBT_EDITED)]


def test_a_repeated_paragraph_counts_each_copy():
    changes = section_changes(_text(SUPPLY, FX, SUPPLY), _text(SUPPLY, FX))

    assert changes.added == [SUPPLY]
    assert changes.removed == [] and changes.modified == []


def test_text_without_blank_lines_compares_line_by_line():
    changes = section_changes(f"{SUPPLY}\n{AI_REG}\n{FX}", f"{SUPPLY}\n{FX}")

    assert changes.added == [AI_REG]


def test_a_short_word_line_is_not_taken_for_a_page_number():
    assert section_changes(_text(SUPPLY, "Civil"), SUPPLY).added == ["Civil"]


def test_an_edited_figure_on_its_own_line_inside_a_paragraph_is_a_change():
    previous = _text(SUPPLY, "Retail stores at year end:\n45\nacross 12 countries.")
    current = _text(SUPPLY, "Retail stores at year end:\n52\nacross 12 countries.")

    changes = section_changes(current, previous)

    assert [(m.old, m.new) for m in changes.modified] == [(
        "Retail stores at year end: 45 across 12 countries.",
        "Retail stores at year end: 52 across 12 countries.",
    )]


def test_a_bare_number_line_is_kept_when_comparing_line_by_line():
    changes = section_changes(f"{SUPPLY}\n52\n{FX}", f"{SUPPLY}\n45\n{FX}")

    assert changes.added == ["52"] and changes.removed == ["45"]


def test_a_marked_page_number_inside_a_paragraph_is_dropped():
    previous = f"{SUPPLY}\n- 14 -\n{FX}\nPage 15 of 80"
    current = f"{SUPPLY}\n- 31 -\n{FX}\nPage 32 of 80"

    assert section_changes(current, previous) == SectionChanges(added=[], removed=[], modified=[])


# ── AC2: edits in place pair up; rewrites don't ──────────────────────────────


def test_a_figure_edited_in_place_is_one_modified_passage():
    changes = section_changes(_text(SUPPLY, DEBT_EDITED), _text(SUPPLY, DEBT))

    assert changes.added == [] and changes.removed == []
    assert len(changes.modified) == 1
    modified = changes.modified[0]
    assert isinstance(modified, Modified)
    assert (modified.old, modified.new) == (DEBT, DEBT_EDITED)
    assert 0.9 < modified.ratio < 1.0


def test_a_few_words_changed_is_one_modified_passage():
    edited = CYBER.replace("regulatory penalties", "fines from regulators")

    changes = section_changes(edited, CYBER)

    assert [(m.old, m.new) for m in changes.modified] == [(CYBER, edited)]
    assert changes.added == [] and changes.removed == []


def test_a_rewritten_paragraph_below_the_threshold_is_added_and_removed():
    rewritten = (
        "Most of the parts in our devices come from a handful of Asian vendors; if one of "
        "them stopped production we might ship late and sell less."
    )

    changes = section_changes(rewritten, SUPPLY)

    assert changes.modified == []
    assert changes.added == [rewritten]
    assert changes.removed == [SUPPLY]


def test_each_edit_pairs_with_its_own_original():
    fx_edited = FX.replace("gross margin", "operating margin")
    cyber_edited = CYBER.replace("customer data", "employee and customer data")

    changes = section_changes(_text(cyber_edited, fx_edited), _text(FX, CYBER))

    assert sorted((m.old, m.new) for m in changes.modified) == sorted(
        [(FX, fx_edited), (CYBER, cyber_edited)]
    )


def test_similarity_sets_the_pairing_threshold():
    edited = CYBER.replace("regulatory penalties", "fines from regulators")

    strict = section_changes(edited, CYBER, similarity=0.99)

    assert strict.modified == []
    assert strict.added == [edited] and strict.removed == [CYBER]


# ── Bounded on 10-K-sized sections ───────────────────────────────────────────

_VOCAB = [f"term{i}" for i in range(1, 4000)]
_WEIGHTS = [1 / i for i in range(1, 4000)]  # Zipf-like, as English word use is


def _paragraphs(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [
        " ".join(rng.choices(_VOCAB, _WEIGHTS, k=rng.randint(40, 160))) + f" figure {i}."
        for i in range(n)
    ]


def _edit(paragraph: str) -> str:
    return paragraph.replace(" figure ", " revised figure ")


def test_500_paragraph_sections_compare_with_few_full_similarity_computations():
    previous = _paragraphs(500, seed=1)
    # Half edited in place, half replaced outright: every paragraph is
    # unmatched, so 500 x 500 = 250,000 candidate pairs.
    current = [_edit(p) for p in previous[:250]] + _paragraphs(250, seed=2)
    ratios_before = section_changes_module.stats["ratio"]

    started = time.perf_counter()
    changes = section_changes(_text(*current), _text(*previous))
    elapsed = time.perf_counter() - started

    # The bounds reject nearly every unrelated pair before the full ratio:
    # only the 250 true edits (and a handful of near misses) get one.
    assert section_changes_module.stats["ratio"] - ratios_before < 1_000
    assert elapsed < 10.0  # under 2 s on an idle machine; generous for CI load
    assert len(changes.modified) == 250
    assert len(changes.added) == 250 and len(changes.removed) == 250


# ── AC3: latest filing vs the one before it ──────────────────────────────────


@pytest.fixture(autouse=True)
def _fresh_caches():
    analysis_cache.clear_caches()
    yield
    analysis_cache.clear_caches()


@pytest.fixture
def edgar(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", _text(SUPPLY, FX, DEBT), mda="Revenue grew 5%."))
    fake.publish(tenk(K2, "2025-11-01", _text(SUPPLY, DEBT_EDITED, AI_REG), mda="Revenue grew 5%."))
    fake.publish(tenq(Q1, "2026-02-01", SUPPLY, mda=_text(FX, "Services revenue grew 12%.")))
    fake.publish(tenq(Q2, "2026-05-01", SUPPLY, mda=_text(FX, "Services revenue grew 14%.")))
    return fake.install(monkeypatch)


def _ref(form: str, filed: str, accession: str) -> dict:
    return {"form": form, "filing_date": filed, "accession": accession}


def test_compares_the_latest_10k_section_with_the_previous_10k(edgar):
    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True and result["reason"] is None
    assert (result["ticker"], result["form"], result["item"]) == (TICKER, "10-K", "1A")
    assert result["current"] == _ref("10-K", "2025-11-01", K2)
    assert result["previous"] == _ref("10-K", "2024-11-01", K1)
    assert result["added"] == [AI_REG]
    assert result["removed"] == [FX]
    assert result["modified"] == [{"old": DEBT, "new": DEBT_EDITED}]
    assert result["counts"] == {"added": 1, "removed": 1, "modified": 1}


def test_unchanged_section_is_found_with_no_changes(edgar):
    result = filing_changes(TICKER, "10-K", "7")

    assert result["found"] is True
    assert result["counts"] == {"added": 0, "removed": 0, "modified": 0}


def test_compares_10q_mda_and_accepts_lowercase_ticker_and_item(edgar):
    result = filing_changes("tstc", "10-Q", "2")

    assert result["found"] is True
    assert result["current"] == _ref("10-Q", "2026-05-01", Q2)
    assert result["previous"] == _ref("10-Q", "2026-02-01", Q1)
    assert [m["new"] for m in result["modified"]] == ["Services revenue grew 14%."]

    assert filing_changes(TICKER, "10-K", "1a")["found"] is True


def test_no_previous_filing_is_not_found_with_a_reason(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", SUPPLY))
    fake.install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is False
    assert "No original 10-K filing before the latest" in result["reason"]
    assert result["current"] == _ref("10-K", "2024-11-01", K1)
    assert result["previous"] is None
    assert result["counts"] == {"added": 0, "removed": 0, "modified": 0}
    assert fake.page_downloads > 0  # looked beyond the recent page first


def test_previous_filing_beyond_the_recent_page_is_found(edgar):
    edgar.recent_size = 3  # K2, Q1, Q2: K1 is only on the older pages

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True
    assert result["previous"] == _ref("10-K", "2024-11-01", K1)
    assert edgar.page_downloads > 0


def test_an_amendment_between_two_10ks_is_skipped_for_the_older_original(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", _text(SUPPLY, FX, DEBT)))
    part_iii_only = tenk("0000320193-25-000050", "2025-02-01", "", omit=("Item 1A", "Item 7"))
    part_iii_only.form = "10-K/A"
    fake.publish(part_iii_only)
    fake.publish(tenk(K2, "2025-11-01", _text(SUPPLY, DEBT_EDITED, AI_REG)))
    fake.install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True, result["reason"]
    assert result["current"] == _ref("10-K", "2025-11-01", K2)
    assert result["previous"] == _ref("10-K", "2024-11-01", K1)
    assert result["counts"] == {"added": 1, "removed": 1, "modified": 1}


AMENDMENT = "0000320193-26-000060"


def _amendment(accession: str, filed: str, risk: str = "", **kwargs):
    filing = tenk(accession, filed, risk, **kwargs)
    filing.form = "10-K/A"
    return filing


def test_a_part_iii_amendment_after_the_latest_10k_compares_the_two_originals(edgar):
    """An April 10-K/A carrying only Part III is the latest 10-K filing; the
    comparison still runs on the two original 10-Ks."""
    edgar.publish(_amendment(AMENDMENT, "2026-04-01", omit=("Item 1A", "Item 7")))

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True, result["reason"]
    assert result["current"] == _ref("10-K", "2025-11-01", K2)
    assert result["previous"] == _ref("10-K", "2024-11-01", K1)
    assert result["counts"] == {"added": 1, "removed": 1, "modified": 1}


def test_a_full_refiling_amendment_is_not_compared_with_its_own_original(edgar):
    edgar.publish(_amendment(AMENDMENT, "2026-01-15", _text(SUPPLY, DEBT_EDITED, AI_REG, TARIFFS)))

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True, result["reason"]
    assert result["current"] == _ref("10-K", "2025-11-01", K2)
    assert result["previous"] == _ref("10-K", "2024-11-01", K1)
    assert result["added"] == [AI_REG]


@pytest.mark.parametrize(
    ("risk", "omit"),
    [("", ("Item 1A", "Item 7")), (_text(SUPPLY, TARIFFS), ())],
    ids=["part-iii", "full-refiling"],
)
def test_the_app_wide_latest_10k_section_still_reads_the_amendment(edgar, risk, omit):
    edgar.publish(_amendment(AMENDMENT, "2026-04-01", risk, omit=omit))
    retriever = analysis_cache.get_retriever(TICKER)

    filing_changes(TICKER, "10-K", "1A")
    section = retriever.get_section("10-K", "1A")

    assert section["found"] is bool(risk)
    assert section["metadata"]["accession"] == AMENDMENT
    assert section["metadata"]["form"] == "10-K/A"
    if risk:
        assert section["text"] == risk


def test_an_amendment_published_after_a_comparison_keeps_the_originals(edgar):
    retriever = analysis_cache.get_retriever(TICKER)
    assert filing_changes(TICKER, "10-K", "1A")["current"]["accession"] == K2

    edgar.publish(_amendment(AMENDMENT, "2026-04-01", omit=("Item 1A", "Item 7")))
    retriever.refresh_latest_filings(["10-K"])
    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True, result["reason"]
    assert result["current"] == _ref("10-K", "2025-11-01", K2)
    assert result["previous"] == _ref("10-K", "2024-11-01", K1)


def test_only_amendments_is_not_found_with_a_reason(monkeypatch):
    fake = FakeEdgar()
    fake.publish(_amendment(AMENDMENT, "2026-04-01", SUPPLY))
    fake.install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is False
    assert result["reason"].startswith("Latest 10-K:")
    assert "No original 10-K filing" in result["reason"]
    assert result["current"] is None


def test_a_refresh_that_keeps_the_latest_filing_does_not_reload_older_pages(edgar):
    edgar.recent_size = 3  # K2, Q1, Q2: K1 is only on the older pages
    retriever = analysis_cache.get_retriever(TICKER)
    first = filing_changes(TICKER, "10-K", "1A")
    downloads = edgar.page_downloads
    assert first["found"] is True and downloads > 0

    retriever.refresh_latest_filings(["10-K"])
    again = filing_changes(TICKER, "10-K", "1A")

    assert again == first
    assert edgar.page_downloads == downloads


def test_previous_is_the_older_filing_when_rows_are_oldest_first(monkeypatch):
    FakeEdgar(filings={"10-K": [
        tenk(K1, "2024-11-01", _text(SUPPLY, FX)),
        tenk(K2, "2025-11-01", _text(SUPPLY, AI_REG)),
    ]}).install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True, result["reason"]
    assert result["current"]["accession"] == K2 and result["previous"]["accession"] == K1


def test_two_filings_on_one_date_compare_with_each_other(monkeypatch):
    first, second = "0000320193-25-000201", "0000320193-25-000102"
    FakeEdgar(filings={"10-K": [
        tenk(K1, "2024-11-01", _text(SUPPLY, FX)),
        tenk(first, "2025-11-01", _text(SUPPLY, AI_REG)),  # latest: first of the tie
        tenk(second, "2025-11-01", _text(SUPPLY, TARIFFS)),
    ]}).install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "1A")

    assert result["found"] is True, result["reason"]
    assert result["current"]["accession"] == first
    assert result["previous"]["accession"] == second
    assert result["added"] == [AI_REG] and result["removed"] == [TARIFFS]


def test_item_missing_from_the_previous_filing_is_not_found(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", SUPPLY, omit=("Item 7",)))
    fake.publish(tenk(K2, "2025-11-01", SUPPLY))
    fake.install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "7")

    assert result["found"] is False
    assert result["reason"].startswith("Previous 10-K:")
    assert "Item 7" in result["reason"]
    assert result["current"] == _ref("10-K", "2025-11-01", K2)
    assert result["previous"] == _ref("10-K", "2024-11-01", K1)


def test_item_missing_from_the_latest_filing_is_not_found(monkeypatch):
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", SUPPLY))
    fake.publish(tenk(K2, "2025-11-01", SUPPLY, omit=("Item 7",)))
    fake.install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "7")

    assert result["found"] is False
    assert result["reason"].startswith("Latest 10-K:")
    assert result["current"] == _ref("10-K", "2025-11-01", K2)
    assert result["previous"] is None


@pytest.mark.parametrize(
    ("form", "item", "valid"),
    [("10-K", "2", "1A, 7"), ("10-Q", "7", "1A, 2"), ("10-K", "1C", "1A, 7"), ("8-K", "1A", "10-K, 10-Q")],
)
def test_unsupported_form_or_item_names_the_valid_ones_without_asking_edgar(edgar, form, item, valid):
    result = filing_changes(TICKER, form, item)

    assert result["found"] is False
    assert valid in result["reason"]
    assert edgar.companies == 0


def test_section_change_items():
    assert SECTION_CHANGE_ITEMS == {"10-K": ("1A", "7"), "10-Q": ("1A", "2")}


def test_unknown_company_raises_value_error(monkeypatch):
    from edgar import CompanyNotFoundError

    fake = FakeEdgar()
    fake.outage = CompanyNotFoundError("NOPE", suggestions=[{"ticker": "NOPX", "company": "NOPX CORP"}])
    fake.install(monkeypatch)

    with pytest.raises(ValueError, match="Company not found"):
        filing_changes("NOPE", "10-K", "1A")


def test_previous_sections_share_one_report_and_are_memoized(edgar):
    retriever = analysis_cache.get_retriever(TICKER)
    previous = edgar.filings["10-K"][1]

    first = retriever.get_previous_section("10-K", "1A")
    again = retriever.get_previous_section("10-K", "1A")
    mda = retriever.get_previous_section("10-K", "7")

    assert first == again
    assert first["found"] and first["metadata"]["accession"] == K1
    assert mda["found"] and mda["text"] == "Revenue grew 5%."
    assert previous.obj_calls == 1
    assert previous.report.parses == 1
    assert previous.report.reads["Item 1A"] == 1


def test_previous_section_of_an_unsupported_item_is_not_found(edgar):
    retriever = analysis_cache.get_retriever(TICKER)

    result = retriever.get_previous_section("10-K", "9")

    assert result["found"] is False and "not supported" in result["text"]


def test_a_refresh_mid_comparison_is_reported_not_compared_with_itself(edgar):
    """The latest 10-K moves (K2 → K3) while its section is being read: the
    "previous" filing is then K2 itself, which must not compare as no change."""
    retriever = analysis_cache.get_retriever(TICKER)
    report = edgar.filings["10-K"][0].report  # K2
    gate, entered = threading.Event(), threading.Event()
    report.gates["Item 1A"], report.entered["Item 1A"] = gate, entered

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(filing_changes, TICKER, "10-K", "1A")
        assert entered.wait(timeout=5)
        edgar.publish(tenk(K3, "2026-11-01", _text(SUPPLY, DEBT_EDITED, AI_REG, TARIFFS)))
        retriever.refresh_latest_filings(["10-K"])
        gate.set()
        raced = pending.result(timeout=5)

    assert raced["found"] is False
    assert "changed while comparing" in raced["reason"]

    retried = filing_changes(TICKER, "10-K", "1A")
    assert retried["found"] is True
    assert retried["current"]["accession"] == K3 and retried["previous"]["accession"] == K2
    assert retried["added"] == [TARIFFS]


# ── AC4: bounded text ────────────────────────────────────────────────────────


def test_format_starts_with_both_filings_and_the_counts(edgar):
    text = format_changes(filing_changes(TICKER, "10-K", "1A"))

    lines = text.splitlines()
    assert lines[0] == f"Changes in {TICKER} 10-K Item 1A"
    assert lines[1] == f"Current: 10-K filed 2025-11-01 (accession {K2})"
    assert lines[2] == f"Previous: 10-K filed 2024-11-01 (accession {K1})"
    assert lines[3] == "Changes: 1 added, 1 removed, 1 modified"
    assert f"Before: {DEBT}\nAfter: {DEBT_EDITED}" in text
    assert f"[Added] {AI_REG}" in text
    assert f"[Removed] {FX}" in text
    assert "not shown" not in text


def test_200_changed_paragraphs_format_within_the_limit_with_full_counts(monkeypatch):
    previous = _paragraphs(220, seed=3)
    current = [_edit(p) for p in previous[:120]] + previous[120:140] + _paragraphs(40, seed=4)
    fake = FakeEdgar()
    fake.publish(tenk(K1, "2024-11-01", _text(*previous)))
    fake.publish(tenk(K2, "2025-11-01", _text(*current)))
    fake.install(monkeypatch)

    result = filing_changes(TICKER, "10-K", "1A")
    assert result["counts"] == {"added": 40, "removed": 80, "modified": 120}
    text = format_changes(result)

    assert len(text) <= 12_000
    assert "Changes: 40 added, 80 removed, 120 modified" in text
    shown = text.count("[Modified]") + text.count("[Added]") + text.count("[Removed]")
    assert 0 < shown < 240
    assert text.endswith(f"{240 - shown} more changes not shown")


def test_a_custom_limit_bounds_the_text():
    previous = _paragraphs(50, seed=5)
    result = {
        "found": True, "reason": None, "ticker": TICKER, "form": "10-Q", "item": "2",
        "current": _ref("10-Q", "2026-05-01", Q2), "previous": _ref("10-Q", "2026-02-01", Q1),
        "added": [], "removed": previous, "modified": [],
        "counts": {"added": 0, "removed": 50, "modified": 0},
    }

    text = format_changes(result, limit=3_000)

    assert len(text) <= 3_000
    shown = text.count("[Removed]")
    assert text.endswith(f"{50 - shown} more changes not shown")


def test_a_long_passage_is_clipped():
    long = "word " * 2_000
    result = {
        "found": True, "reason": None, "ticker": TICKER, "form": "10-K", "item": "7",
        "current": _ref("10-K", "2025-11-01", K2), "previous": _ref("10-K", "2024-11-01", K1),
        "added": [long.strip(), AI_REG], "removed": [], "modified": [],
        "counts": {"added": 2, "removed": 0, "modified": 0},
    }

    text = format_changes(result)

    assert len(text) < 2_000
    assert "…" in text and f"[Added] {AI_REG}" in text


def _modified_result(old: str, new: str) -> dict:
    return {
        "found": True, "reason": None, "ticker": TICKER, "form": "10-K", "item": "1A",
        "current": _ref("10-K", "2025-11-01", K2), "previous": _ref("10-K", "2024-11-01", K1),
        "added": [], "removed": [], "modified": [{"old": old, "new": new}],
        "counts": {"added": 0, "removed": 0, "modified": 1},
    }


def _before_after(text: str) -> tuple[str, str]:
    before = next(ln for ln in text.splitlines() if ln.startswith("Before: "))
    after = next(ln for ln in text.splitlines() if ln.startswith("After: "))
    return before.removeprefix("Before: "), after.removeprefix("After: ")


def test_an_edit_past_the_clip_length_shows_in_the_excerpts():
    old = "A" * 2000
    new = "A" * 2000 + " new sentence."

    before, after = _before_after(format_changes(_modified_result(old, new)))

    assert before != after
    assert "new sentence." in after
    assert len(before) <= 1_500 and len(after) <= 1_500


def test_an_edit_deep_in_a_long_passage_is_shown_with_context():
    words = [f"word{i}" for i in range(600)]
    old = " ".join(words)
    new = " ".join(words[:450] + ["revised"] + words[451:])

    before, after = _before_after(format_changes(_modified_result(old, new)))

    assert "word450" in before and "word450" not in after and "revised" in after
    assert "word449" in before and "word449" in after  # context before the edit
    assert "word451" in before and "word451" in after  # and after it
    assert before.startswith("…") and before.endswith("…")
    assert len(before) <= 1_500 and len(after) <= 1_500


def test_excerpts_of_different_long_passages_always_differ():
    rng = random.Random(7)
    alphabet = ["A" * 40, "B", "word", "x" * 900, "y"]
    for _ in range(300):
        old = " ".join(rng.choices(alphabet, k=rng.randint(1, 12)))
        tokens = old.split(" ")
        i = rng.randrange(len(tokens) + 1)
        edit = rng.choice(["insert", "delete", "replace", "append-char"])
        if edit == "insert":
            tokens.insert(i, rng.choice(alphabet))
        elif edit == "delete" and len(tokens) > 1:
            tokens.pop(min(i, len(tokens) - 1))
        elif edit == "replace":
            tokens[min(i, len(tokens) - 1)] = rng.choice(alphabet) + "z"
        else:
            tokens[min(i, len(tokens) - 1)] += "q"
        new = " ".join(tokens)
        if new == old:
            continue

        before, after = _before_after(format_changes(_modified_result(old, new)))

        assert before != after, (old, new)
        assert len(before) <= 1_500 and len(after) <= 1_500


def test_format_of_no_changes_says_so(edgar):
    assert format_changes(filing_changes(TICKER, "10-K", "7")).endswith("No changes.")


def test_format_of_not_found_is_the_reason(edgar):
    result = filing_changes(TICKER, "10-K", "2")

    assert format_changes(result) == result["reason"]


# ── The planner eval knows every SEC tool ────────────────────────────────────


def test_planner_eval_tool_names_match_the_sec_tools():
    from agents.tools.sec_tools import create_sec_tools
    from tests.conftest import SEC_TOOL_NAMES
    from tests.sec_fakes import CountingChatModel

    # CountingChatModel fails any sync call; building the tools makes none.
    assert SEC_TOOL_NAMES == {t.name for t in create_sec_tools(TICKER, CountingChatModel())}


# ── AC6: no LLM stack ────────────────────────────────────────────────────────


def test_module_imports_neither_langchain_nor_langgraph():
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys, agents.sec_workflow.section_changes; "
         "print(sorted(m for m in sys.modules if m.split('.')[0].startswith(('langchain', 'langgraph'))))"],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True, text=True, timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
