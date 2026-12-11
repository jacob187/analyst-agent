from edgar import Company, CompanyNotFoundError
import copy
import json
import logging
import threading
from collections.abc import Callable
from typing import Literal, Optional, Dict, Any

from cachetools import LRUCache

logger = logging.getLogger(__name__)

# Item code → edgartools __getitem__ key for each form.
# 10-K: items are unique across all parts; keys are "Item X" strings.
# 10-Q: installed edgartools 3.x resolves via chunked_document, so bare
#        "Item X" keys work.  "Item 3" = Market Risk (Part I),
#        "Item 1A" = Risk Factors (Part II).
_TENK_ITEM_KEYS: Dict[str, str] = {
    "1":  "Item 1",   # Business
    "1A": "Item 1A",  # Risk Factors
    "1C": "Item 1C",  # Cybersecurity (SEC-mandated since 2023)
    "3":  "Item 3",   # Legal Proceedings
    "7":  "Item 7",   # MD&A
    "7A": "Item 7A",  # Quantitative / Qualitative Market Risk
}

_TENQ_ITEM_KEYS: Dict[str, str] = {
    "1A": "Item 1A",  # Risk Factors (Part II)
    "2":  "Item 2",   # MD&A (Part I)
    "3":  "Item 3",   # Market Risk (Part I)
    "4":  "Item 4",   # Controls and Procedures (Part I)
    "5":  "Item 5",   # Other Information (Part II — insider trading etc.)
}

# Form → lazy-cache attribute stem on SECDataRetrieval (``_{stem}_filing`` etc.).
_FORM_SLOTS: Dict[str, str] = {"10-K": "tenk", "10-Q": "tenq", "8-K": "eightk", "20-F": "twentyf"}

# Extraction memo entries per retriever (retrievers are themselves LRU-bounded
# in analysis_cache). A filing has ~15 sections the tools ask for.
_EXTRACTION_MEMO_SIZE = 64


# ── Per-retriever extraction memo ────────────────────────────────────────────
#
# Chat tools and the filings endpoint call the section getters concurrently
# from worker threads. edgartools caches nothing across report objects and
# its own lazy parse (``cached_property`` / ``Document._sections``) is an
# unlocked check-then-set, so concurrent first calls each built a report
# object and re-ran section detection. This state makes each step run once:
#
# - ``form_locks[slot]`` (RLock): loading a form's filing + report object, and
#   ``refresh_latest_filings`` swapping them. Report object and metadata are
#   read together under it so a memo key never pairs a new accession with
#   the old filing's text.
# - ``parse_locks[slot]``: first access of ``report.sections`` (the document
#   parse + section detection), so two different sections share one parse.
# - ``flights[key]``: one lock (+ result) per extraction key
#   ``(form, accession, kind, *args)``. Concurrent misses on one key extract
#   once; different keys extract in parallel. Only successful results are
#   kept, so a failed attempt is retried by the next caller.
#
# Nesting: flight → parse, and form → guard (refresh). The form lock is taken
# and released before a flight, never inside one; ``guard`` is a leaf. Flight
# locks are plain Locks: an extraction must not call a memoized getter with
# its own key (it would deadlock). None does; getters that use another getter
# (``get_mda_raw`` → ``get_section``) call it outside any flight.
#
# State lives in the instance ``__dict__`` and is created on first use.


class _Flight:
    __slots__ = ("lock", "value")

    def __init__(self):
        self.lock = threading.Lock()
        self.value: Optional[Dict[str, Any]] = None


class _MemoState:
    def __init__(self):
        self.guard = threading.Lock()
        self.flights: LRUCache = LRUCache(maxsize=_EXTRACTION_MEMO_SIZE)
        self.form_locks = {slot: threading.RLock() for slot in _FORM_SLOTS.values()}
        self.parse_locks = {slot: threading.Lock() for slot in _FORM_SLOTS.values()}


_memo_init_lock = threading.Lock()


def _memo_state(retriever) -> _MemoState:
    state = retriever.__dict__.get("_memo_state")
    if state is None:
        with _memo_init_lock:
            state = retriever.__dict__.setdefault("_memo_state", _MemoState())
    return state


def _form_lock(retriever, slot: str) -> threading.RLock:
    return _memo_state(retriever).form_locks[slot]


def _load_report(retriever, form: str):
    """``(report object, FilingMetadata)`` for ``form``, loaded at most once
    and read together. Raises if the filing is unavailable."""
    slot = _FORM_SLOTS[form]
    with _form_lock(retriever, slot):
        report = getattr(retriever, f"get_{slot}")()
        return report, getattr(retriever, f"_{slot}_metadata")


def _eightk_report(retriever, report):
    """``report`` (a pinned ``(EightK, FilingMetadata)``), else the
    retriever's current 8-K via ``_load_report``."""
    return report if report is not None else _load_report(retriever, "8-K")


def _forget_form(retriever, form: str) -> None:
    """Drop every memoized extraction for ``form``. A thread still extracting
    under a dropped key finishes into its own flight, unreachable from here."""
    state = _memo_state(retriever)
    with state.guard:
        for key in [k for k in state.flights if k[0] == form]:
            del state.flights[key]


def _found(result: Dict[str, Any]) -> bool:
    return result.get("found") is True


def _memoized_extract(
    retriever,
    form: str,
    report,
    metadata,
    key_parts: tuple,
    extract: Callable[[], Dict[str, Any]],
    keep: Callable[[Dict[str, Any]], bool] = _found,
) -> Dict[str, Any]:
    """``extract()`` once per ``(form, accession, *key_parts)``; concurrent
    callers wait for the first. Results ``keep`` rejects (errors, not-found)
    are returned but not stored. Exceptions propagate unstored. The memo
    keeps its own copy, so mutating a result can't change it."""
    state = _memo_state(retriever)
    accession = metadata.accession if metadata is not None else None
    key = (form, accession, *key_parts)
    with state.guard:
        flight = state.flights.get(key)
        if flight is None:
            flight = state.flights[key] = _Flight()
    with flight.lock:
        if flight.value is None:
            slot = _FORM_SLOTS[form]
            with state.parse_locks[slot]:
                # edgartools parses + detects sections on first access and
                # caches it on the report; later accesses are free.
                getattr(report, "sections", None)
            result = extract()
            if keep(result):
                flight.value = copy.deepcopy(result)
            return result
        return copy.deepcopy(flight.value)


class FilingMetadata:
    """Metadata for SEC filings to track provenance."""

    def __init__(
        self,
        form: str,
        cik: str,
        accession: str,
        filing_date: str,
        period_of_report: str,
        company_name: str,
    ):
        self.form = form
        self.cik = cik
        self.accession = accession
        self.filing_date = filing_date
        self.period_of_report = period_of_report
        self.company_name = company_name

    @classmethod
    def from_filing(cls, filing) -> "FilingMetadata":
        """Metadata of an edgartools ``EntityFiling``."""
        return cls(
            form=filing.form,
            cik=str(filing.cik),
            accession=filing.accession_number,
            filing_date=str(filing.filing_date),
            period_of_report=str(filing.period_of_report),
            company_name=filing.company,
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "form": self.form,
            "cik": self.cik,
            "accession": self.accession,
            "filing_date": self.filing_date,
            "period_of_report": self.period_of_report,
            "company_name": self.company_name,
        }

    def __str__(self) -> str:
        if self.form == "10-K":
            return f"Form {self.form} filed {self.filing_date}, Period: Year ended {self.period_of_report}"
        elif self.form == "10-Q":
            return f"Form {self.form} filed {self.filing_date}, Period: Quarter ended {self.period_of_report}"
        else:
            return f"Form {self.form} filed {self.filing_date}, Period: {self.period_of_report}"


# A ``Company``'s submissions are a recent page (at least the last year or
# 1000 filings), fetched in one request on first use, plus older pages that
# edgartools downloads one request each on a full load: ``get_filings``
# defaults to ``trigger_full_load=True``. New filings only ever land on the
# recent page.


def _latest(company, form: str):
    """The company's latest ``form`` filing (None if it has none): from the
    recent page, loading the older pages only when it has none."""
    return company.latest(form=form)


def _latest_recent(company, form: str):
    """The latest ``form`` filing on the company's recent page (None if it
    has none there). Never downloads the older pages."""
    return company.get_filings(form=form, trigger_full_load=False).latest(1)


def _previous(company, form: str, latest: FilingMetadata):
    """The newest original ``form`` filing (no ``/A`` amendment) other than
    ``latest`` and filed no later than it, ties broken by the higher
    accession; None if there is none. Reads the recent page, loading the
    older pages only when the recent page has no such filing."""
    for full_load in (False, True):
        filings = company.get_filings(form=form, amendments=False, trigger_full_load=full_load)
        earlier = [
            f for f in (filings[i] for i in range(len(filings)))
            if f.accession_number != latest.accession and str(f.filing_date) <= latest.filing_date
        ]
        if earlier:
            return max(earlier, key=lambda f: (str(f.filing_date), f.accession_number))
    return None


class EightKReport:
    """One loaded 8-K (``SECDataRetrieval.latest_8k``) with the retriever's
    8-K getters, all reading this filing and citing its metadata."""

    def __init__(self, retriever: "SECDataRetrieval", report):
        self._retriever = retriever
        self._report = report  # (EightK, FilingMetadata), read together

    def get_8k_overview(self) -> Dict[str, Any]:
        return self._retriever.get_8k_overview(report=self._report)

    def get_8k_item(self, item: str) -> Dict[str, Any]:
        return self._retriever.get_8k_item(item, report=self._report)

    def get_earnings_data(self) -> Dict[str, Any]:
        return self._retriever.get_earnings_data(report=self._report)


class SECDataRetrieval:
    def __init__(self, ticker: str):
        # edgar.set_identity is called once at process startup from api/main.py
        # because it sets a process-global identity in edgartools. Per-instance
        # calls race last-writer-wins under concurrent users.
        self.ticker = ticker
        try:
            self.company = Company(ticker)
        except CompanyNotFoundError as e:
            suggestions = [s["ticker"] for s in e.suggestions[:3]]
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            raise ValueError(f"Company not found: '{ticker}'.{hint}") from e
        # Lazy caches
        self._tenk_filing = None
        self._tenq_filing = None
        self._eightk_filing = None
        self._twentyf_filing = None
        self._tenk_obj = None
        self._tenq_obj = None
        self._eightk_obj = None
        self._twentyf_obj = None
        self._tenk_metadata = None
        self._tenq_metadata = None
        self._eightk_metadata = None
        self._twentyf_metadata = None
        # Forms a full-history lookup found no filing of (see refresh).
        self._absent_forms: set[str] = set()
        # Form → (latest accession, newest original filing, original before
        # it) for the section-change pair, under the form lock (see
        # ``_originals``).
        self._original_filings: Dict[str, tuple[str, Any, Any]] = {}
        # Form → accession → (report object, FilingMetadata) of an original
        # in that pair other than the latest filing.
        self._original_reports: Dict[str, Dict[str, tuple[Any, FilingMetadata]]] = {}

    # Lazy getters for filings (EntityFiling objects). Each form's load runs
    # under its form lock so concurrent first calls fetch and build once.
    def get_tenk_filing(self):
        with _form_lock(self, "tenk"):
            if self._tenk_filing is None:
                self._tenk_filing = self._fetch_company_tenk_filing()
                if self._tenk_filing is None:
                    raise ValueError(f"No 10-K available for {self.ticker}")
            return self._tenk_filing

    def get_tenq_filing(self):
        with _form_lock(self, "tenq"):
            if self._tenq_filing is None:
                self._tenq_filing = self._fetch_company_tenq_filing()
                if self._tenq_filing is None:
                    raise ValueError(f"No 10-Q available for {self.ticker}")
            return self._tenq_filing

    # Lazy getters for filing objects (TenK/TenQ objects)
    def get_tenk(self):
        with _form_lock(self, "tenk"):
            if self._tenk_obj is None:
                filing = self.get_tenk_filing()
                self._tenk_obj = filing.obj()
            return self._tenk_obj

    def get_tenq(self):
        with _form_lock(self, "tenq"):
            if self._tenq_obj is None:
                filing = self.get_tenq_filing()
                self._tenq_obj = filing.obj()
            return self._tenq_obj

    def get_eightk_filing(self):
        with _form_lock(self, "eightk"):
            if self._eightk_filing is None:
                self._eightk_filing = self._fetch_latest_eightk_filing()
                if self._eightk_filing is None:
                    raise ValueError(f"No 8-K available for {self.ticker}")
            return self._eightk_filing

    def get_eightk(self):
        with _form_lock(self, "eightk"):
            if self._eightk_obj is None:
                filing = self.get_eightk_filing()
                self._eightk_obj = filing.obj()
            return self._eightk_obj

    def get_twentyf_filing(self):
        with _form_lock(self, "twentyf"):
            if self._twentyf_filing is None:
                self._twentyf_filing = self._fetch_company_twentyf_filing()
                if self._twentyf_filing is None:
                    raise ValueError(f"No 20-F available for {self.ticker}")
            return self._twentyf_filing

    def get_twentyf(self):
        """Return parsed TwentyF object.

        edgartools v5 TwentyF provides named accessors: .risk_factors,
        .management_discussion, .balance_sheet, .income_statement,
        .business, .key_information, .financial_information.
        """
        with _form_lock(self, "twentyf"):
            if self._twentyf_obj is None:
                filing = self.get_twentyf_filing()
                self._twentyf_obj = filing.obj()
            return self._twentyf_obj

    # Private fetchers
    def _fetch_latest(self, form: str):
        filing = _latest(self.company, form)
        if filing is None:
            print(f"No {form} filing found for {self.company.name}")
            return None
        print(f"{form} filing found")
        setattr(self, f"_{_FORM_SLOTS[form]}_metadata", FilingMetadata.from_filing(filing))
        return filing

    def _fetch_company_tenk_filing(self):
        return self._fetch_latest("10-K")

    def _fetch_company_tenq_filing(self):
        return self._fetch_latest("10-Q")

    def _fetch_company_twentyf_filing(self):
        return self._fetch_latest("20-F")

    def _fetch_latest_eightk_filing(self):
        return self._fetch_latest("8-K")

    def refresh_latest_filings(
        self, forms, reuse_company: bool = False,
    ) -> Dict[str, Optional[FilingMetadata]]:
        """Re-read the company's filing index from EDGAR and return each
        form's latest filing metadata (None where the company has none).

        edgartools' ``Company`` loads its submissions once and caches them, so a
        long-lived retriever never sees a newly published filing. This builds
        one fresh ``Company`` and reads only its recent submissions page (one
        request, whatever the number of forms) and, for each form whose latest
        accession differs from the cached one, swaps in the new filing and
        drops that form's parsed object and memoized extractions so section
        getters read the new filing. A form missing from the recent page is
        resolved by ``_latest_beyond_recent``, which downloads the older pages
        at most once per retriever. ``reuse_company`` skips the rebuild for a
        retriever whose ``Company`` was built just now (it has not loaded its
        submissions yet).
        """
        company = self.company if reuse_company else Company(self.ticker)
        latest = {form: _latest_recent(company, form) for form in forms}
        missing = [form for form, filing in latest.items() if filing is None]
        if missing:
            latest.update(self._latest_beyond_recent(company, missing))
        self.company = company
        metas: Dict[str, Optional[FilingMetadata]] = {}
        for form, filing in latest.items():
            if filing is None:
                metas[form] = None
                continue
            slot = _FORM_SLOTS[form]
            meta = FilingMetadata.from_filing(filing)
            with _form_lock(self, slot):
                current = getattr(self, f"_{slot}_metadata")
                if current is None or current.accession != meta.accession:
                    setattr(self, f"_{slot}_filing", filing)
                    setattr(self, f"_{slot}_obj", None)
                    setattr(self, f"_{slot}_metadata", meta)
                    _forget_form(self, form)
                metas[form] = getattr(self, f"_{slot}_metadata")
        return metas

    def _latest_beyond_recent(self, company, forms) -> Dict[str, Any]:
        """Latest filing of each of ``forms``, none of which is on
        ``company``'s recent page. New filings land on the recent page, so
        the filing this retriever already holds is still the latest, and a
        form the full history lacked is still absent; only a form with
        neither downloads the older pages (once per ``Company``)."""
        latest: Dict[str, Any] = {}
        for form in forms:
            held = getattr(self, f"_{_FORM_SLOTS[form]}_filing")
            if held is not None or form in self._absent_forms:
                latest[form] = held
                continue
            latest[form] = _latest(company, form)
            if latest[form] is None:
                self._absent_forms.add(form)
        return latest

    # ── 8-K public methods ────────────────────────────────────────────────
    #
    # Each getter loads the retriever's current 8-K, unless given ``report``
    # (from ``latest_8k``), which pins it to one already-loaded filing.

    def latest_8k(self) -> "EightKReport":
        """The latest 8-K, loaded once: its getters all read this filing,
        even if a refresh moves the retriever to a newer 8-K meanwhile, so
        an overview and the text read after it describe the same filing.
        Raises if no 8-K is available."""
        return EightKReport(self, _load_report(self, "8-K"))

    def get_8k_overview(self, *, report=None) -> Dict[str, Any]:
        """Overview of the latest 8-K: items, content type, earnings flag, dates.

        The ``content_type`` field is rule-based (no LLM call) and classifies the
        filing as 'earnings', 'cybersecurity', 'director_change', etc.
        ``to_context(detail="standard")`` returns a ~300-token LLM-friendly summary.
        """
        try:
            eightk, meta = _eightk_report(self, report)

            def extract() -> Dict[str, Any]:
                return {
                    "items": eightk.items,
                    "content_type": eightk.content_type,
                    "is_amendment": eightk.is_amendment,
                    "has_earnings": eightk.has_earnings,
                    "has_press_release": eightk.has_press_release,
                    "date_of_report": eightk.date_of_report,
                    "context": eightk.to_context(detail="standard"),
                    "metadata": meta.to_dict() if meta else {},
                    "found": True,
                }

            return _memoized_extract(self, "8-K", eightk, meta, ("overview",), extract)
        except Exception as e:
            logger.warning("[%s] 8-K overview extraction failed: %s", self.ticker, e)
            return {"found": False, "text": f"Error fetching 8-K overview: {e}", "metadata": {}}

    def get_8k_item(self, item: str, *, report=None) -> Dict[str, Any]:
        """Extract text for a specific 8-K item number (e.g. '2.02', '1.01').

        Uses ``EightK.__getitem__`` which accepts formats like '2.02',
        'Item 2.02', or 'item_202'.  Returns the same dict shape as
        ``get_section`` for consistency.
        """
        item = (item or "").strip()
        if not item:
            # A blank key would ask edgartools for item '' — a FutureWarning
            # today and a SectionNotFoundError in edgartools 6.0.
            meta = report[1] if report is not None else self._eightk_metadata
            metadata = meta.to_dict() if meta else {}
            return {"text": "No 8-K item number given (e.g. '2.02').", "metadata": metadata, "found": False}
        try:
            eightk, meta = _eightk_report(self, report)

            def extract() -> Dict[str, Any]:
                try:
                    text = eightk[item]
                except KeyError:
                    # edgartools 6.0 raises SectionNotFoundError (a KeyError) for
                    # an item the filing doesn't contain; today it returns None.
                    text = None
                found = text is not None and bool(str(text).strip())
                return {
                    "text": str(text) if found else f"Item {item} not found in 8-K",
                    "metadata": meta.to_dict() if meta else {},
                    "found": found,
                }

            return _memoized_extract(self, "8-K", eightk, meta, ("item", item), extract)
        except Exception as e:
            logger.warning("[%s] 8-K item %s extraction failed: %s", self.ticker, item, e)
            return {"text": f"Error extracting 8-K item {item}: {e}", "metadata": {}, "found": False}

    def get_earnings_data(self, *, report=None) -> Dict[str, Any]:
        """Structured earnings from 8-K Item 2.02 + EX-99.1 press release.

        Uses edgartools v5 ``EarningsRelease`` to parse income statement,
        balance sheet, and cash flow tables from the press release exhibit.
        Returns raw JSON-serializable dicts — the LLM analysis layer in
        ``sec_llm_models.py`` handles interpretation.
        """
        try:
            eightk, meta = _eightk_report(self, report)

            def extract() -> Dict[str, Any]:
                metadata = meta.to_dict() if meta else {}

                if not eightk.has_earnings:
                    return {
                        "has_earnings": False,
                        "reason": "Latest 8-K does not contain Item 2.02 earnings or lacks parseable EX-99.1",
                        "metadata": metadata,
                    }

                earnings = eightk.earnings
                result: Dict[str, Any] = {
                    "has_earnings": True,
                    "detected_scale": str(earnings.detected_scale),
                    "context": earnings.to_context(detail="standard"),
                    "metadata": metadata,
                }

                # Each financial table is optional — some press releases omit them
                if earnings.income_statement:
                    result["income_statement"] = json.loads(
                        earnings.income_statement.dataframe.to_json(orient="split")
                    )
                if earnings.balance_sheet:
                    result["balance_sheet"] = json.loads(
                        earnings.balance_sheet.dataframe.to_json(orient="split")
                    )
                if earnings.cash_flow_statement:
                    result["cash_flow"] = json.loads(
                        earnings.cash_flow_statement.dataframe.to_json(orient="split")
                    )

                return result

            return _memoized_extract(
                self, "8-K", eightk, meta, ("earnings",), extract,
                keep=lambda result: result.get("has_earnings") is True,
            )
        except Exception as e:
            logger.warning("[%s] 8-K earnings extraction failed: %s", self.ticker, e)
            return {"has_earnings": False, "reason": f"Error parsing earnings: {e}", "metadata": {}}

    def get_section(self, form: Literal["10-K", "10-Q", "20-F"], item: str) -> Dict[str, Any]:
        """Extract one section from a 10-K, 10-Q, or 20-F filing.

        Returns {"text", "metadata", "found"} where metadata includes the
        accession_number — the stable key for future database caching.
        The DB layer will wrap this method, not the tool layer above it.

        Item codes:
          10-K: "1" business, "1A" risk factors, "1C" cybersecurity,
                "3" legal proceedings, "7" MD&A, "7A" market risk
          10-Q: "1A" risk factors, "2" MD&A, "3" market risk,
                "4" controls, "5" other information
          20-F: "1A" risk factors (via .risk_factors),
                "7" MD&A (via .management_discussion)
        """
        try:
            if form == "20-F":
                return self._get_twentyf_section(item)
            filing_obj, metadata = _load_report(self, form)
            key = (_TENK_ITEM_KEYS if form == "10-K" else _TENQ_ITEM_KEYS).get(item)

            if key is None:
                return {
                    "text": f"Item '{item}' not supported for {form}",
                    "metadata": metadata.to_dict() if metadata else {},
                    "found": False,
                }

            def extract() -> Dict[str, Any]:
                text = filing_obj[key]
                found = text is not None and bool(str(text).strip())
                if not found:
                    text = f"Section {key} not found in {form} filing"

                return {
                    "text": str(text) if text else "",
                    "metadata": metadata.to_dict() if metadata else {},
                    "found": found,
                }

            return _memoized_extract(self, form, filing_obj, metadata, ("section", item), extract)

        except Exception as e:
            logger.warning("[%s] %s Item %s extraction failed: %s", self.ticker, form, item, e)
            return {"text": f"Error extracting {item} from {form}: {e}", "metadata": {}, "found": False}

    def _get_twentyf_section(self, item: str) -> Dict[str, Any]:
        """Extract a section from a 20-F filing using named accessors.

        edgartools' TwentyF class uses property accessors rather than
        bracket-style item keys. We map the same item codes used for
        10-K (e.g., "1A" for risk factors, "7" for MD&A) to the
        corresponding TwentyF properties.
        """
        # Map 10-K item codes to TwentyF named properties
        _TWENTYF_ACCESSOR_MAP = {
            "1A": "risk_factors",
            "7": "management_discussion",
            "1": "business",
        }

        accessor = _TWENTYF_ACCESSOR_MAP.get(item)
        if accessor is None:
            return {
                "text": f"Item '{item}' not supported for 20-F",
                "metadata": self._twentyf_metadata.to_dict() if self._twentyf_metadata else {},
                "found": False,
            }

        try:
            obj, metadata = _load_report(self, "20-F")

            def extract() -> Dict[str, Any]:
                text = getattr(obj, accessor, None)
                found = text is not None and bool(str(text).strip())

                return {
                    "text": str(text) if found else f"Section {accessor} not found in 20-F filing",
                    "metadata": metadata.to_dict() if metadata else {},
                    "found": found,
                }

            return _memoized_extract(self, "20-F", obj, metadata, ("section", item), extract)
        except Exception as e:
            logger.warning("[%s] 20-F Item %s extraction failed: %s", self.ticker, item, e)
            return {"text": f"Error extracting {item} from 20-F: {e}", "metadata": {}, "found": False}

    # ── Section-change pair: the newest original filing and the one before ──
    #
    # A 10-K/A or 10-Q/A (often Part III only) can be the latest filing of its
    # form; what changed in a section compares originals only. These getters
    # serve that comparison; ``get_section`` keeps reading the latest filing.

    def _originals(self, form: str):
        """``(newest, before)``: the newest original (non-amendment) ``form``
        filing and the original filed before it (``_previous`` ordering), each
        None if there is none. The newest is the latest filing unless that is
        an amendment. Looked up once per latest accession, so a refresh that
        keeps the latest filing doesn't re-read older submission pages. Call
        under the form lock."""
        slot = _FORM_SLOTS[form]
        latest_filing = getattr(self, f"get_{slot}_filing")()  # loads the latest + its metadata
        latest = getattr(self, f"_{slot}_metadata")
        held = self._original_filings.get(form)
        if held is None or held[0] != latest.accession:
            newest = latest_filing if latest.form == form else _previous(self.company, form, latest)
            before = None
            if newest is not None:
                before = _previous(self.company, form, FilingMetadata.from_filing(newest))
            held = self._original_filings[form] = (latest.accession, newest, before)
            kept = {f.accession_number for f in (newest, before) if f is not None}
            reports = self._original_reports.setdefault(form, {})
            for accession in [a for a in reports if a not in kept]:
                del reports[accession]
        return held[1], held[2]

    def _original_report(self, form: str, previous: bool):
        """``(report object, FilingMetadata)`` of the newest original ``form``
        filing, or with ``previous`` the original before it; ``(None, None)``
        if there is none. The latest filing's report is the one
        ``get_section`` reads; another's is built once while it stays in the
        pair, so its sections share one build and parse."""
        slot = _FORM_SLOTS[form]
        with _form_lock(self, slot):
            filing = self._originals(form)[1 if previous else 0]
            if filing is None:
                return None, None
            if filing.accession_number == getattr(self, f"_{slot}_metadata").accession:
                return _load_report(self, form)
            reports = self._original_reports[form]
            if filing.accession_number not in reports:
                reports[filing.accession_number] = (filing.obj(), FilingMetadata.from_filing(filing))
            return reports[filing.accession_number]

    def _original_section(self, form: str, item: str, previous: bool) -> Dict[str, Any]:
        which = "previous" if previous else "newest original"
        try:
            key = {"10-K": _TENK_ITEM_KEYS, "10-Q": _TENQ_ITEM_KEYS}.get(form, {}).get(item)
            if key is None:
                return {"text": f"Item '{item}' not supported for {form}", "metadata": {}, "found": False}
            report, metadata = self._original_report(form, previous)
            if report is None:
                missing = f"before the latest original {form} " if previous else ""
                return {
                    "text": f"No original {form} filing {missing}for {self.ticker}",
                    "metadata": {},
                    "found": False,
                }

            def extract() -> Dict[str, Any]:
                text = report[key]
                found = text is not None and bool(str(text).strip())
                return {
                    "text": str(text) if found else f"Section {key} not found in {form} filing",
                    "metadata": metadata.to_dict(),
                    "found": found,
                }

            # Same memo key as ``get_section``: the latest filing's sections
            # are extracted once for both.
            return _memoized_extract(self, form, report, metadata, ("section", item), extract)
        except Exception as e:
            logger.warning("[%s] %s %s Item %s extraction failed: %s", self.ticker, which, form, item, e)
            return {"text": f"Error extracting {item} from {which} {form}: {e}", "metadata": {}, "found": False}

    def get_original_section(self, form: Literal["10-K", "10-Q"], item: str) -> Dict[str, Any]:
        """``get_section`` for the newest original (non-amendment) ``form``
        filing: the latest one unless that is a ``/A`` amendment, then the
        newest original filed before it. ``{"text", "metadata", "found"}``,
        memoized under that filing's accession. Not found (with the reason in
        ``text``) when the company has only amendments of ``form`` or the
        filing lacks the section."""
        return self._original_section(form, item, previous=False)

    def get_previous_section(self, form: Literal["10-K", "10-Q"], item: str) -> Dict[str, Any]:
        """``get_section`` for the original ``form`` filing before the newest
        original (see ``get_original_section``): ``{"text", "metadata",
        "found"}``, memoized under that filing's accession. Not found (with
        the reason in ``text``) when the company has no earlier original
        ``form`` or that filing lacks the section."""
        return self._original_section(form, item, previous=True)

    def get_mda_raw(self, form: Literal["10-K", "10-Q", "20-F"] = "10-K") -> Dict[str, Any]:
        """MD&A: Item 7 from 10-K/20-F, Item 2 from 10-Q."""
        return self.get_section(form, "7" if form in ("10-K", "20-F") else "2")

    def get_risk_factors_raw(self, form: Literal["10-K", "10-Q", "20-F"] = "10-K") -> Dict[str, Any]:
        """Risk Factors: Item 1A in all forms."""
        return self.get_section(form, "1A")

    def get_business_raw(self) -> Dict[str, Any]:
        """Company Business overview — 10-K Item 1."""
        return self.get_section("10-K", "1")

    def get_cybersecurity_raw(self) -> Dict[str, Any]:
        """Cybersecurity risk management — 10-K Item 1C (SEC-mandated since 2023)."""
        return self.get_section("10-K", "1C")

    def get_legal_proceedings_raw(self) -> Dict[str, Any]:
        """Legal Proceedings — 10-K Item 3."""
        return self.get_section("10-K", "3")

    def get_market_risk_raw(self, form: Literal["10-K", "10-Q"] = "10-K") -> Dict[str, Any]:
        """Market Risk: Item 7A from 10-K, Item 3 from 10-Q."""
        return self.get_section(form, "7A" if form == "10-K" else "3")

    def get_balance_sheet(
        self, form: Literal["10-K", "10-Q", "both"] = "both"
    ) -> Dict[str, Any]:
        """Get balance sheet data with metadata."""
        return self.extract_balance_sheet_as_json(form)

    def get_income_statement(self, form: Literal["10-K", "10-Q"] = "10-K") -> Optional[dict]:
        """Income statement from 10-K or 10-Q as a JSON-serializable dict.

        Returns the XBRL-parsed income statement DataFrame in ``orient="split"``
        format, or ``None`` if the filing is unavailable or lacks XBRL data.
        """
        try:
            obj = self.get_tenk() if form == "10-K" else self.get_tenq()
            stmt = obj.financials.income_statement()
            if stmt is None:
                return None
            return json.loads(stmt.to_dataframe().to_json(orient="split"))
        except Exception:
            return None

    def get_cashflow_statement(self, form: Literal["10-K", "10-Q"] = "10-K") -> Optional[dict]:
        """Cash flow statement from 10-K or 10-Q as a JSON-serializable dict.

        Returns the XBRL-parsed cash flow statement DataFrame in ``orient="split"``
        format, or ``None`` if the filing is unavailable or lacks XBRL data.
        """
        try:
            obj = self.get_tenk() if form == "10-K" else self.get_tenq()
            stmt = obj.financials.cashflow_statement()
            if stmt is None:
                return None
            return json.loads(stmt.to_dataframe().to_json(orient="split"))
        except Exception:
            return None

    def xbrl_extract(
        self,
        form: Literal["10-K", "10-Q"],
        name: str,
        extract: Callable[[Any, FilingMetadata], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """``extract(financials, metadata)`` over the latest ``form``'s XBRL
        financials, memoized per accession under ``name`` like the section
        extracts (kept only when ``found``; a refresh to a newer filing drops
        it). Raises if the filing is unavailable."""
        report, metadata = _load_report(self, form)
        # No report object: XBRL needs no document parse (see _memoized_extract).
        return _memoized_extract(
            self, form, None, metadata, ("xbrl", name),
            lambda: extract(report.financials, metadata),
        )

    # Legacy methods for backward compatibility (updated to be form-aware)
    def extract_risk_factors(self, form: Literal["10-K", "10-Q"] = "10-K") -> str:
        """Extract risk factors from specified filing form."""
        print(f"Extracting risk factors from {form}")
        result = self.get_section(form, "1A")
        return result["text"]

    def extract_management_discussion(
        self, form: Literal["10-K", "10-Q"] = "10-K"
    ) -> str:
        """Extract management discussion from specified filing form."""
        print(f"Extracting management discussion from {form}")
        if form == "10-K":
            result = self.get_section(form, "7")
        else:  # 10-Q
            result = self.get_section(form, "2")
        return result["text"]

    def balance_sheet_text(
        self, form: Literal["10-K", "10-Q"] = "10-K"
    ) -> tuple[str, Optional[FilingMetadata]]:
        """``(balance sheet as text, metadata of the filing it came from)``,
        read together so a concurrent refresh can't pair one filing's
        balance sheet with another's accession."""
        report, metadata = _load_report(self, form)
        return report.financials.balance_sheet().to_dataframe().to_string(), metadata

    def extract_balance_sheet_as_str(
        self, which: Literal["tenk", "tenq", "both", "10-K", "10-Q"] = "both"
    ) -> dict[str, str]:
        print("Extracting balance sheet as string")
        out: dict[str, str] = {}

        # Handle both old and new parameter formats
        include_tenk = which in ("tenk", "both", "10-K")
        include_tenq = which in ("tenq", "both", "10-Q")

        if include_tenk:
            out["tenk"], _ = self.balance_sheet_text("10-K")
        if include_tenq:
            try:
                out["tenq"], _ = self.balance_sheet_text("10-Q")
            except Exception as e:
                out["tenq_error"] = str(e)
        return out

    def extract_balance_sheet_as_json(
        self, which: Literal["tenk", "tenq", "both", "10-K", "10-Q"] = "both"
    ) -> dict:
        """
        Extract balance sheets from 10-K and/or 10-Q filings and convert to JSON-serializable format.
        Includes filing metadata for provenance.
        """
        print("Extracting balance sheet as JSON")
        out: dict[str, Optional[dict]] = {}

        # Handle both old and new parameter formats
        include_tenk = which in ("tenk", "both", "10-K")
        include_tenq = which in ("tenq", "both", "10-Q")

        if include_tenk:
            tenk = self.get_tenk()
            out["tenk"] = json.loads(
                tenk.financials.balance_sheet()
                .to_dataframe()
                .to_json(orient="split")
            )
            # Add metadata for provenance
            if self._tenk_metadata:
                out["tenk_metadata"] = self._tenk_metadata.to_dict()

        if include_tenq:
            try:
                tenq = self.get_tenq()
                out["tenq"] = json.loads(
                    tenq.financials.balance_sheet()
                    .to_dataframe()
                    .to_json(orient="split")
                )
                # Add metadata for provenance
                if self._tenq_metadata:
                    out["tenq_metadata"] = self._tenq_metadata.to_dict()
            except Exception as e:
                out["tenq_error"] = str(e)
                if self._tenq_metadata:
                    out["tenq_metadata"] = self._tenq_metadata.to_dict()
                else:
                    out["tenq_metadata"] = {
                        "error": "Filing information unavailable due to error"
                    }
        return out
