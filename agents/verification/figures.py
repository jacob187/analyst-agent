"""Check the dollar figures in a chat answer against the company's XBRL
face statements (#60). Pure and deterministic: no LLM, no I/O.

``check_figures(text, facts)`` finds each ``$`` amount whose own words name
a statement line ("net sales of $391.0 billion", "$93.7B in net income", a
table row labelled "Revenue"), works out the fiscal period it is for, and
compares it with the filing's facts for that line and period:

- **verified**: a fact is within half a unit of the figure's last stated
  digit ("$416.2 billion" matches 416,161,000,000);
- **mismatch**: the period is stated explicitly, the filing reports the line
  for it, and no fact is within one unit of the last stated digit
  ("$420 billion" against 416,161,000,000);
- otherwise no check at all.

A wrong ⚠ on a correct figure costs more than a missing ✓, so anything that
could make a correct figure look wrong is left unchecked rather than flagged:

- the figure names no line, or a qualified one ("Services revenue", "revenue
  from China", "adjusted EPS", "cost of revenue", "revenue and net income");
- growth, deltas, comparisons and bounds ("grew by $12B", "up $8B", "a $12B
  increase", "from $383B", "over $400B", "$1B to $2B");
- forward-looking, TTM, non-GAAP, segment or combined figures (the whole
  sentence);
- relative or unrecognised periods ("last year", "a year ago", "3Q25",
  "calendar 2025": the whole sentence);
- unscaled figures under $1M that aren't per share, and any unscaled figure
  in an answer that states its units ("in millions");
- per-share figures unless they name EPS ("diluted EPS", "earned $6.08 per
  diluted share", "net income of $X, or $6.08 per diluted share");
- a figure whose sign contradicts the filing's but whose size matches;
- another company's figure: the nearest possessive or subject before it
  names someone else ("Microsoft's revenue", "Alphabet reported revenue",
  "MSFT's"), or a table row or column header does.

Whose figure: ``entity_names`` (ticker, company name, short forms) and the
generic "the company", "it", "its", "we", "our", "management" mean the chat's
company. Any other capitalised possessive or subject is another company; with
no ``entity_names`` every one is.

Periods: a fiscal year, quarter or year-to-date mention in the same sentence
(or table header / row label, or the enclosing heading). Figures with no
period, or a relative one ("the latest quarter", "Q3", "full-year"), can be
verified against the latest period of each kind but are never flagged: the
answer may be quoting a period the 10-K/10-Q don't cover (a Q4 from an
earnings release, a trailing twelve months). A bare year ("2025", "Q3
2025") is the fiscal year when the filer's fiscal year is the calendar
year; otherwise it can verify but not mismatch.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Literal

from agents.sec_workflow.statement_facts import StatementFact

Status = Literal["verified", "mismatch"]

# Concept name of the computed free-cash-flow fact (OCF less capex).
FREE_CASH_FLOW = "FreeCashFlow"
FREE_CASH_FLOW_LABEL = "Free cash flow (cash from operations minus capital expenditures)"

# Slack on every comparison, relative to the filing value (float noise).
REL_EPSILON = 1e-6


@dataclass(frozen=True)
class FigureCheck:
    """One checked figure. ``start``/``end`` are offsets into the checked
    text, so ``text == source[start:end]``."""

    text: str
    start: int
    end: int
    status: Status
    concept: str
    label: str
    fiscal_period: str
    filing_value: float
    form: str
    accession: str

    def to_json(self) -> dict:
        return asdict(self)


# ── Concepts and their synonyms ──────────────────────────────────────────────


@dataclass(frozen=True)
class _Concept:
    concepts: tuple[str, ...]  # edgartools names; a figure matches any of them
    signed: bool = False  # sign is meaningful (else magnitudes are compared)
    per_share: bool = False
    cue_only: bool = False  # names EPS only for "$X per share" figures


_EPS_DILUTED = "us-gaap_EarningsPerShareDiluted"
_EPS_BASIC = "us-gaap_EarningsPerShareBasic"
_EPS_BOTH = "us-gaap_EarningsPerShareBasicAndDiluted"
_OCF = (
    "us-gaap_NetCashProvidedByUsedInOperatingActivities",
    "us-gaap_NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
_CAPEX = (
    "us-gaap_PaymentsToAcquirePropertyPlantAndEquipment",
    "us-gaap_PaymentsToAcquireProductiveAssets",
)

CONCEPTS: dict[str, _Concept] = {
    "revenue": _Concept((
        "us-gaap_Revenues",
        "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap_RevenueFromContractWithCustomerIncludingAssessedTax",
        "us-gaap_SalesRevenueNet",
    )),
    "gross_profit": _Concept(("us-gaap_GrossProfit",)),
    "operating_income": _Concept(("us-gaap_OperatingIncomeLoss",), signed=True),
    "net_income": _Concept(("us-gaap_NetIncomeLoss", "us-gaap_ProfitLoss"), signed=True),
    "rnd": _Concept((
        "us-gaap_ResearchAndDevelopmentExpense",
        "us-gaap_ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    )),
    "sga": _Concept(("us-gaap_SellingGeneralAndAdministrativeExpense",)),
    "operating_cash_flow": _Concept(_OCF, signed=True),
    "capex": _Concept(_CAPEX),
    "free_cash_flow": _Concept((FREE_CASH_FLOW,), signed=True),
    "total_assets": _Concept(("us-gaap_Assets",)),
    "total_liabilities": _Concept(("us-gaap_Liabilities",)),
    "cash": _Concept(("us-gaap_CashAndCashEquivalentsAtCarryingValue",)),
    "equity": _Concept(("us-gaap_StockholdersEquity",), signed=True),
    "total_equity": _Concept((
        "us-gaap_StockholdersEquity",
        "us-gaap_StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ), signed=True),
    "eps": _Concept((_EPS_DILUTED, _EPS_BASIC, _EPS_BOTH), signed=True, per_share=True),
    "eps_diluted": _Concept((_EPS_DILUTED, _EPS_BOTH), signed=True, per_share=True),
    "eps_basic": _Concept((_EPS_BASIC, _EPS_BOTH), signed=True, per_share=True),
    "earnings": _Concept((_EPS_DILUTED, _EPS_BASIC, _EPS_BOTH), signed=True, per_share=True,
                         cue_only=True),
}

_APOS = r"['’]?"
_HOLDERS = r"(?:share|stock)holders?" + _APOS

# (pattern, concept key or None, negative). None marks a phrase that contains
# a synonym but names something else ("cost of revenue"); the longest match
# wins, so it shadows the synonym inside it.
_SYNONYMS: tuple[tuple[str, str | None, bool], ...] = (
    (r"revenues?", "revenue", False),
    (r"net\s+sales", "revenue", False),
    (r"total\s+sales", "revenue", False),
    (r"cost\s+of\s+(?:revenues?|sales|goods(?:\s+and\s+services)?\s+sold)", None, False),
    (r"(?:deferred|unearned)\s+revenues?", None, False),
    (r"gross\s+(?:profit|margin)", "gross_profit", False),
    (r"operating\s+(?:income|profit)", "operating_income", False),
    (r"income\s+from\s+operations", "operating_income", False),
    (r"operating\s+loss", "operating_income", True),
    (r"loss\s+from\s+operations", "operating_income", True),
    (r"net\s+(?:income|earnings|profit)", "net_income", False),
    (r"net\s+loss", "net_income", True),
    (r"research\s+(?:and|&)\s+development(?:\s+(?:expenses?|costs?|spending|spend))?", "rnd", False),
    (r"R\s?&\s?D(?:\s+(?:expenses?|costs?|spending|spend))?", "rnd", False),
    (r"selling,?\s+general,?\s+(?:and|&)\s+administrative(?:\s+(?:expenses?|costs?))?", "sga", False),
    (r"SG\s?&\s?A(?:\s+(?:expenses?|costs?))?", "sga", False),
    (r"operating\s+cash\s+flows?", "operating_cash_flow", False),
    (r"cash\s+flows?\s+from\s+(?:operations|operating\s+activities)", "operating_cash_flow", False),
    (r"(?:net\s+)?cash\s+(?:generated|provided)\s+(?:by|from)\s+(?:operations|operating\s+activities)",
     "operating_cash_flow", False),
    (r"cash\s+from\s+operations", "operating_cash_flow", False),
    (r"OCF", "operating_cash_flow", False),
    (r"(?:net\s+)?cash\s+used\s+(?:in|by)\s+(?:operations|operating\s+activities)",
     "operating_cash_flow", True),
    (r"capital\s+(?:expenditures?|spending)", "capex", False),
    (r"cap-?ex", "capex", False),
    (r"(?:payments\s+for\s+(?:the\s+)?acquisition\s+of|purchases\s+of|payments\s+to\s+acquire)"
     r"\s+property,?\s+plant,?\s+(?:and|&)\s+equipment", "capex", False),
    (r"free\s+cash\s+flows?", "free_cash_flow", False),
    (r"FCF", "free_cash_flow", False),
    (r"total\s+assets", "total_assets", False),
    (r"total\s+liabilities", "total_liabilities", False),
    (r"total\s+liabilities\s+(?:and|&)\s+(?:" + _HOLDERS + r"\s+)?(?:equity|deficit)", None, False),
    (r"cash\s+(?:and|&)\s+(?:cash\s+)?equivalents", "cash", False),
    (r"cash,?\s+(?:(?:and|&)\s+)?(?:cash\s+)?equivalents,?\s+(?:and|&|plus)\s+"
     r"(?:restricted|marketable|short[- ]term|investments?)\w*", None, False),
    (_HOLDERS + r"\s+equity", "equity", False),
    (_HOLDERS + r"\s+deficit", "equity", True),
    (r"total\s+equity", "total_equity", False),
    (r"diluted\s+(?:EPS|earnings\s+per\s+share|net\s+income\s+per\s+share)", "eps_diluted", False),
    (r"(?:EPS|earnings\s+per\s+share)\s*(?:\(\s*diluted\s*\)|,\s*diluted)", "eps_diluted", False),
    (r"(?:earnings|net\s+income)\s+per\s+diluted\s+share", "eps_diluted", False),
    (r"diluted\s+(?:net\s+)?loss\s+per\s+share|(?:net\s+)?loss\s+per\s+diluted\s+share", "eps_diluted", True),
    (r"basic\s+(?:EPS|earnings\s+per\s+share|net\s+income\s+per\s+share)", "eps_basic", False),
    (r"(?:EPS|earnings\s+per\s+share)\s*(?:\(\s*basic\s*\)|,\s*basic)", "eps_basic", False),
    (r"(?:earnings|net\s+income)\s+per\s+basic\s+share", "eps_basic", False),
    (r"basic\s+(?:net\s+)?loss\s+per\s+share|(?:net\s+)?loss\s+per\s+basic\s+share", "eps_basic", True),
    (r"EPS|earnings\s+per\s+share|net\s+income\s+per\s+share", "eps", False),
    (r"(?:net\s+)?loss\s+per\s+share", "eps", True),
    (r"earn(?:ed|s|ings)", "earnings", False),
)

_SYNONYM_RES = tuple(
    (re.compile(r"(?<![\w-])(?:" + pattern + r")(?![\w-])", re.IGNORECASE), key, negative)
    for pattern, key, negative in _SYNONYMS
)

# Words that may sit right before a synonym without qualifying it: "total
# revenue", "Apple's revenue", "FY2025 revenue". Anything else ("Services
# revenue", "adjusted EPS", "U.S. revenue") makes it a different line.
_QUALIFIER_OK = frozenset("""
    total net the its their our a an and or of in on at for with as to by was were is are be been
    had has have reported posted generated recorded delivered achieved booked produced showed shows
    saw consolidated overall gaap annual quarterly yearly fiscal full-year full year quarter record
    company company's while whereas but also both which that where when then so however meanwhile
    latest recent current this period months month ended ending diluted basic including
""".split())

# Words allowed between a synonym and its figure ("revenue was about $391B").
_GAP_GLUE = frozenset("""
    was were is are of at to totaled totalled totaling totalling total totals reached reaches came
    comes coming in stood stands amounted amounts amounting approximately approx about roughly around
    some circa close the a an for fiscal year quarter full-year annual ended ending as with be been
    being hit hits landed equal equaled equalled equaling equals which it reported posted recorded
    generated net its their during months month period then
""".split())

# Words allowed between a figure and a synonym after it ("$391B in revenue").
_FOLLOW_GLUE = frozenset("in of the total net worth its annual quarterly consolidated fiscal full-year".split())

_HEDGES = frozenset("approximately approx about roughly around some circa close".split())

# A synonym followed by one of these is a different measure ("revenue
# growth", "net income attributable to noncontrolling interests").
_FOLLOW_BLOCK = frozenset("""
    per growth grew grow grows mix share shares recognition run-rate run backlog guidance estimate
    estimates estimated target targets outlook from contribution contributions increase increased
    increases decrease decreased decreases decline declined declines gain gained gains drop dropped
    drops rise rose rises change changes changed multiple multiples yield margin margins ratio
    ratios attributable available excluding ex before after less minus plus forecast forecasts
    consensus beat miss missed shortfall jumped fell climbed improved improvement expansion
    contraction cagr yoy year-over-year sequentially beginning segment segments by per-share guided
    expectations expected projected trend trends rate rates impact effect adjustment adjustments
    compared versus vs vs. relative
""".split())

# Just before a figure: it's a delta, a comparison or a bound, not a level.
_SKIP_BEFORE = frozenset("""
    by up down grew grow grows growing increased increase increases increasing decreased decrease
    decreases rose rise rises risen fell fall falls declined decline declines dropped drop drops
    jumped jump climbed gained gain added adding change changed changes improved improvement swung
    swing plus additional extra incremental another difference shortfall beat beats missed miss
    exceeded surpassed topped growth expanded contracted shrank lost
    from versus vs vs. compared against relative than prior previous year-ago
    over nearly almost above below under exceeding exceeds beyond least most upwards north south
    just only
""".split())

# Just after a figure: "$12B increase", "$5B more than".
_SKIP_AFTER = frozenset("""
    increase increases decrease decreases decline declines rise drop jump gain gains more less
    higher lower growth improvement change year-over-year yoy sequential sequentially above below
    ahead short shortfall beat miss uplift boost reduction swing difference delta gap premium
    discount increment incremental hit headwind tailwind impact
""".split())

_NEGATIVE_AFTER = frozenset("loss deficit outflow".split())

# Anywhere in the sentence: not a reported GAAP face-statement level.
_SENTENCE_SKIP_RE = re.compile(
    r"(?<![\w-])(?:ttm|trailing|ltm|last\s+twelve\s+months|annuali[sz]ed|run[- ]rate|guidance|guided"
    r"|forecast\w*|consensus|estimate[sd]?|expect\w*|projected|projections?|outlook|targets?"
    r"|anticipat\w*|pro[- ]forma|hypothetical\w*|non[- ]gaap|adjusted|constant\s+currency|organic"
    r"|excluding|segments?|combined|would|could|might|cagr)(?![\w-])",
    re.IGNORECASE,
)

# The answer states its own units, so an unscaled "$391,035" may be millions.
_UNITS_STATED_RE = re.compile(
    r"in\s+(?:thousands|millions|billions)|\(\s*(?:\$|usd)?\s*(?:000s?|thousands|millions|billions|mm|m|b|bn)\s*\)"
    r"|\$\s?(?:000s?|mm|m|b|bn)(?![\w.,\d])|usd\s+(?:thousands|millions|billions)",
    re.IGNORECASE,
)


# ── Figures ──────────────────────────────────────────────────────────────────

_SCALES = {
    "thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6,
    "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12, "t": 1e12,
}

_FIGURE_RE = re.compile(
    r"\$\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\d%])"
    r"(?:\s?(?P<word>(?:thousand|million|billion|trillion)s?|mn|bn)(?![a-z])"
    r"|(?P<letter>[kmbt])(?![a-z0-9]))?",
    re.IGNORECASE,
)

_PER_SHARE_RE = re.compile(
    r"\s*(?:per|/|a)\s*(?P<kind>diluted\s+|basic\s+)?share(?![\w-])", re.IGNORECASE
)
_PER_OTHER_RE = re.compile(r"\s*(?:per|/)\s*[a-z]", re.IGNORECASE)


@dataclass
class _Figure:
    start: int  # sentence-relative, at the "$"
    end: int
    lead: int  # start including a "US" prefix ("US$420 billion")
    tail: int  # end including a per-share suffix ("$6.08 per diluted share")
    value: float  # unsigned
    unit: float  # one unit of the last stated digit, in dollars
    loose_unit: float  # one unit of the last significant digit (hedged figures)
    scaled: bool
    per_share: str | None  # None, or "" (either), "diluted", "basic"
    negative: bool
    skip: bool = False  # another currency, "per employee", part of a list/range


_LIST_WORDS = frozenset({"and", "or", "to", "through", "versus", "vs", "vs.", "then"})


def _figures(s: str) -> list[_Figure]:
    figures: list[_Figure] = []
    for m in _FIGURE_RE.finditer(s):
        start, end = m.start(), m.end()
        us_prefix = s[max(0, start - 2):start].upper() == "US" and (start < 3 or not s[start - 3].isalnum())
        # C$, A$, HK$ ... are other currencies; US$ is dollars.
        skip = bool(start) and s[start - 1].isalpha() and not us_prefix
        num = m["num"].replace(",", "")
        decimals = len(num.split(".")[1]) if "." in num else 0
        word = (m["word"] or m["letter"] or "").lower()
        if word.endswith("s") and word[:-1] in _SCALES:
            word = word[:-1]
        scaled = bool(word)
        scale = _SCALES[word] if scaled else 1.0
        unit = loose = 10.0 ** -decimals * scale
        if decimals == 0:
            zeros = len(num) - len(num.rstrip("0")) if num.rstrip("0") else 0
            loose = 10.0 ** zeros * scale
            if not scaled:
                unit = loose  # "$391,000,000,000" is stated to the billion
        rest = s[end:]
        per_share = None
        tail = end
        ps = _PER_SHARE_RE.match(rest)
        if ps and not scaled:
            per_share = (ps["kind"] or "").strip().lower()
            tail = end + ps.end()
        elif _PER_OTHER_RE.match(rest):
            skip = True  # "$X per employee", "$X/year"
        lead = start - 2 if us_prefix else start
        before = s[:lead]
        negative = (
            (before.endswith(("-", "\u2212")) and (len(before) < 2 or not before[-2].isalnum()))
            or (before.endswith("(") and s[tail:tail + 1] == ")")
            or re.search(r"(?:negative|minus)\s*$", before, re.IGNORECASE) is not None
            or (_words(s[tail:])[:1] or [""])[0] in _NEGATIVE_AFTER
        )
        figures.append(_Figure(
            start=start, end=end, lead=lead, tail=tail, value=float(num) * scale, unit=unit,
            loose_unit=loose, scaled=scaled, per_share=per_share, negative=bool(negative), skip=skip,
        ))
    # Lists and ranges ("$391B and $93.7B", "$1B-$2B", "$383B to $391B")
    # can't be told apart: skip every member. "$93.7B, or $6.08 per share"
    # mixes units, so it isn't one.
    for a, b in zip(figures, figures[1:]):
        if (a.per_share is None) == (b.per_share is None) and set(_words(s[a.tail:b.lead])) <= _LIST_WORDS:
            a.skip = b.skip = True
    return figures


# ── Words ────────────────────────────────────────────────────────────────────

_WORD_RE = re.compile(r"[A-Za-z0-9$%][A-Za-z0-9$%'’.&/-]*")


def _words(s: str) -> list[str]:
    words = []
    for w in _WORD_RE.findall(s):
        w = w.lower().replace("’", "'")
        if w not in ("vs.", "approx.") and w.endswith("."):
            w = w.rstrip(".")
        if w:
            words.append(w)
    return words


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_PERIOD_WORD_RE = re.compile(
    r"(?:fy)?'?\d{2,4}|fy|q[1-4]|\d{1,2},?|(?:first|second|third|fourth|1st|2nd|3rd|4th)(?:-quarter)?"
    r"|quarters?|years?|fiscal|months?|nine|six|three|half|ytd|year-to-date|full-year|nine-month"
    r"|six-month|three-month|ended|ending|annual|9m|6m|"
    r"(?:january|february|march|april|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
)


def _is_period_word(word: str) -> bool:
    return bool(_PERIOD_WORD_RE.fullmatch(word))


def _glue_only(s: str, glue: frozenset[str], limit: int) -> bool:
    words = _words(s)
    return len(words) <= limit and all(w in glue or _is_period_word(w) for w in words)


# ── Periods ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Period:
    kind: str  # FY | Q | YTD | LATEST_FY | LATEST_Q | DATE | UNRESOLVED
    year: int | None = None
    quarter: int | None = None
    months: int | None = None
    explicit: bool = False  # a stated fiscal period: may be flagged as a mismatch
    calendar: bool = False  # a bare year: fiscal only for calendar-year filers
    end: date | None = None
    date_kind: str | None = None  # FY | Q | YTD | None (any)


_UNRESOLVED = _Period("UNRESOLVED")

_QWORDS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
_MONTH_RE = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
             r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE_RE = _MONTH_RE + r"\.?\s+\d{1,2},?\s+\d{4}"
_QPART = r"(?:Q(?P<q>[1-4])|(?P<qw>first|second|third|fourth|1st|2nd|3rd|4th)[- ]quarter)"
_FYPART = r"(?:fiscal\s+(?:year\s+)?|FY\s?)['’]?(?P<y>\d{4}|\d{2})"


def _year(text: str) -> int:
    y = int(text)
    return y + 2000 if y < 100 else y


def _quarter_of(m: re.Match) -> int:
    groups = m.groupdict()
    return int(groups["q"]) if groups.get("q") else _QWORDS[groups["qw"].lower()]


def _months_of(m: re.Match) -> int | None:
    word = (m.groupdict().get("m") or "").lower()
    return {"nine": 9, "9": 9, "six": 6, "6": 6}.get(word)


def _parse_date(text: str) -> date | None:
    m = re.match(r"([a-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", text, re.IGNORECASE)
    if not m:
        return None
    try:
        return date(int(m[3]), _MONTHS.index(m[1][:3].lower()) + 1, int(m[2]))
    except ValueError:
        return None


def _date_period(m: re.Match) -> _Period:
    end = _parse_date(m["date"])
    if end is None:
        return _UNRESOLVED
    kind = (m.groupdict().get("kind") or "").lower()
    if not kind:
        date_kind = None
    elif "year" in kind:
        date_kind = "FY"
    elif "quarter" in kind or kind.startswith(("three", "3")):
        date_kind = "Q"
    else:
        date_kind = "YTD"
    return _Period("DATE", end=end, date_kind=date_kind, explicit=True)


# Priority order: the first pattern to claim a span wins it.
_PERIOD_PATTERNS: tuple[tuple[str, object], ...] = (
    (_QPART + r"(?:\s+of)?\s+" + _FYPART,
     lambda m: _Period("Q", year=_year(m["y"]), quarter=_quarter_of(m), explicit=True)),
    (_FYPART + r"\s+" + _QPART,
     lambda m: _Period("Q", year=_year(m["y"]), quarter=_quarter_of(m), explicit=True)),
    (r"fiscal\s+" + _QPART + r"(?:\s+of)?\s+['’]?(?P<y>\d{4}|\d{2})",
     lambda m: _Period("Q", year=_year(m["y"]), quarter=_quarter_of(m), explicit=True)),
    (r"(?:(?:the\s+)?first\s+)?(?P<m>nine|six|9|6)[- ]months?(?:\s+(?:of|ended|ending|in))?\s+" + _FYPART,
     lambda m: _Period("YTD", year=_year(m["y"]), months=_months_of(m), explicit=True)),
    (r"(?P<m>9|6)M\s?" + _FYPART,
     lambda m: _Period("YTD", year=_year(m["y"]), months=_months_of(m), explicit=True)),
    (r"(?:first\s+half|H1)(?:\s+of)?\s+" + _FYPART,
     lambda m: _Period("YTD", year=_year(m["y"]), months=6, explicit=True)),
    (r"(?P<kind>(?:fiscal\s+)?year|quarter|(?:three|nine|six|3|9|6)[- ]months?)\s+end(?:ed|ing)\s+(?:on\s+)?"
     r"(?P<date>" + _DATE_RE + r")", _date_period),
    (r"(?:as\s+of|at)\s+(?P<date>" + _DATE_RE + r")", _date_period),
    (_FYPART, lambda m: _Period("FY", year=_year(m["y"]), explicit=True)),
    (r"(?P<y>\d{4})\s+fiscal\s+year", lambda m: _Period("FY", year=_year(m["y"]), explicit=True)),
    (_QPART + r"(?:\s+of)?\s+(?P<y>(?:19|20)\d{2})",
     lambda m: _Period("Q", year=_year(m["y"]), quarter=_quarter_of(m), explicit=True, calendar=True)),
    (r"(?P<y>(?:19|20)\d{2})\s+Q(?P<q>[1-4])",
     lambda m: _Period("Q", year=_year(m["y"]), quarter=_quarter_of(m), explicit=True, calendar=True)),
    # Periods this checker can't place: the sentence is skipped.
    (r"[1-4]Q\s?['’]?\d{2,4}|H[12]\s?['’]?\d{2,4}|H2|(?:second|back)\s+half"
     r"|(?:CY|calendar(?:\s+year)?)\s?['’]?\d{2,4}"
     r"|(?:prior|previous|preceding|last|this|current|next|coming|same)\s+(?:fiscal\s+)?(?:years?|quarters?|period)"
     r"|year[- ](?:ago|earlier)|a\s+year\s+(?:ago|earlier|before)|prior[- ]year"
     r"|(?:past|last|previous)\s+(?:\w+\s+)?(?:years|quarters)|annually|since\s+(?:19|20)\d{2}"
     r"|(?:19|20)\d{2}\s*(?:-|–|—|/|to|through)\s*(?:19|20)?\d{2}"
     r"|" + _DATE_RE + r"|" + _MONTH_RE + r"\.?\s+(?:quarter|(?:19|20)\d{2})"
     r"|(?:three|3)[- ]months?", lambda m: _UNRESOLVED),
    (r"(?:(?:the\s+)?first\s+)?(?P<m>nine|six)[- ]months?|(?P<m2>9|6)M",
     lambda m: _Period("YTD", months=_months_of(m) or {"9": 9, "6": 6}.get(m["m2"] or ""))),
    (r"year[- ]to[- ]date|YTD", lambda m: _Period("YTD")),
    (r"first\s+half|H1", lambda m: _Period("YTD", months=6)),
    (_QPART, lambda m: _Period("Q", quarter=_quarter_of(m))),
    (r"(?:latest|most\s+recent|last|the)\s+(?:reported\s+)?(?:fiscal\s+)?quarter|quarterly",
     lambda m: _Period("LATEST_Q")),
    (r"(?:latest|most\s+recent)\s+(?:full\s+)?(?:fiscal\s+)?year|full[- ]year"
     r"|the\s+(?:full\s+)?(?:fiscal\s+)?year|annual|fiscal\s+year",
     lambda m: _Period("LATEST_FY")),
    (r"(?<![\d.,'’$])(?P<y>(?:19|20)\d{2})(?![%]|[.,]\d)",
     lambda m: _Period("FY", year=_year(m["y"]), explicit=True, calendar=True)),
)

_PERIOD_RES = tuple(
    (re.compile(r"(?<![\w-])(?:" + pattern + r")(?![\w-])", re.IGNORECASE), build)
    for pattern, build in _PERIOD_PATTERNS
)


@dataclass(frozen=True)
class _Mention:
    start: int
    end: int
    period: _Period


def _period_mentions(s: str) -> list[_Mention]:
    taken: list[tuple[int, int]] = []
    mentions: list[_Mention] = []
    for regex, build in _PERIOD_RES:
        for m in regex.finditer(s):
            if any(m.start() < e and s_ < m.end() for s_, e in taken):
                continue
            taken.append((m.start(), m.end()))
            mentions.append(_Mention(m.start(), m.end(), build(m)))
    return sorted(mentions, key=lambda x: x.start)


# ── Concept mentions ─────────────────────────────────────────────────────────


@dataclass
class _ConceptMention:
    start: int
    end: int
    key: str | None
    negative: bool
    blocked: bool = False


def _concept_mentions(s: str) -> list[_ConceptMention]:
    found = []
    for regex, key, negative in _SYNONYM_RES:
        for m in regex.finditer(s):
            found.append(_ConceptMention(m.start(), m.end(), key, negative))
    found.sort(key=lambda c: (-(c.end - c.start), c.start))
    chosen: list[_ConceptMention] = []
    for c in found:
        if not any(c.start < o.end and o.start < c.end for o in chosen):
            chosen.append(c)
    chosen.sort(key=lambda c: c.start)

    for c in chosen:
        if c.key is None:
            c.blocked = True
            continue
        before = _words(s[:c.start])
        prev = before[-1] if before else None
        if prev is not None and not CONCEPTS[c.key].cue_only and not (
            prev in _QUALIFIER_OK or prev.endswith("'s") or prev[0] in "$0123456789"
            or prev.rstrip("s") in _SCALES or _is_period_word(prev)  # "...$110.0 billion; net income"
        ):
            c.blocked = True  # "Services revenue", "adjusted EPS"
        after = s[c.end:]
        next_words = _words(after)
        if next_words and next_words[0] in _FOLLOW_BLOCK:
            c.blocked = True  # "revenue growth", "revenue from Services"
        qualifier = re.match(
            r"\s+(?:in|for|of|at|across|within)\s+(?:(?:the|its|a)\s+)?(?P<w>[A-Z][\w'’.&-]*)", after
        )
        if qualifier and not _is_period_word(qualifier["w"].lower().rstrip(".")):
            c.blocked = True  # "revenue in China", "revenue for iPhone"
    # "Revenue and net income were $391B and $93.7B": which is which?
    for a, b in zip(chosen, chosen[1:]):
        if set(_words(s[a.end:b.start])) <= {"and", "or", "&", "plus", "as", "well"}:
            a.blocked = b.blocked = True
    return chosen


# ── Whose figure: the chat's company or another one ─────────────────────────

# Subjects that mean the chat's company without naming it.
_SELF_WORDS = frozenset("it its we our company firm management".split())
# Capitalised words that name no company.
_NEUTRAL_WORDS = frozenset("""
    sec edgar gaap xbrl fasb u.s us usd yoy today investors analysts shareholders stockholders
""".split())
# Table header words that name no company ("| Metric | Value |").
_HEADER_WORDS = frozenset("""
    metric metrics line item items value values amount amounts figure figures measure category
    result results financials financial data actual actuals statement source filing form number
    numbers key summary highlights kpi
""".split())
# "Alphabet reported revenue", "NVIDIA has generated $X in net income".
_REPORT_VERBS = frozenset("""
    report reports reported post posts posted generate generates generated record records recorded
    deliver delivers delivered achieve achieves achieved book books booked produce produces produced
    earn earns earned had has have make makes made see sees saw log logs logged recognize recognizes
    recognized bring brings brought spend spends spent pay pays paid incur incurs incurred realize
    realizes realized register registers registered
""".split())
_AUXILIARIES = frozenset("also then again still reportedly ultimately has have had just recently previously".split())
_CONNECTORS = frozenset({"&", "of"})  # inside a name: "Bank of America", "Procter & Gamble"
_CORPORATE_SUFFIXES = frozenset("""
    inc incorporated corp corporation co company companies ltd limited plc llc lp holdings holding
    group sa nv ag se com &
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z0-9$%][\w$%'’.&-]*|&")
_BREAK_RE = re.compile(r"[,;:()\[\]—–\"“”|\n]")
_POSSESSIVE_RE = re.compile(r"(?P<base>.+?)(?:'s|(?<=s)')")


def _entity_key(name: str) -> str:
    """``name`` lower-cased without punctuation, possessive, a leading "the"
    or corporate suffixes: "Apple Inc." → "apple", "AMAZON COM INC" → "amazon"."""
    text = name.lower().replace("’", "'")
    text = re.sub(r"'s?$", "", text)
    text = re.sub(r"/[a-z]{2,}/", " ", text)  # EDGAR's state tag: "BANK OF AMERICA CORP /DE/"
    words = re.sub(r"[^\w&\s-]", " ", text).split()
    while words and words[0] == "the":
        words.pop(0)
    while len(words) > 1 and words[-1] in _CORPORATE_SUFFIXES:  # not a ticker "SE"
        words.pop()
    return " ".join(words)


def company_names(ticker: str, name: str | None) -> tuple[str, ...]:
    """The names that mean the company itself: its ticker, its registered
    name, that name without its corporate suffix ("Apple Inc." → "Apple") and
    the first word of that ("Meta Platforms, Inc." → "Meta")."""
    names = [ticker]
    if name:
        core = _entity_key(name)
        names.append(name)
        if core:
            names.append(core)
            first = core.split()[0]
            if len(first) >= 3:
                names.append(first)
    return tuple(dict.fromkeys(names))


def _neutral(word: str) -> bool:
    w = word.lower().replace("’", "'").rstrip(".")
    return (not w or w in _QUALIFIER_OK or w in _GAP_GLUE or w in _NEUTRAL_WORDS
            or w[0] in "$%0123456789" or _is_period_word(w))


def _is_self(words: Sequence[str], names: frozenset[str]) -> bool:
    """Whether ``words`` (or their tail: "Notably Apple") name the company."""
    return any(_entity_key(" ".join(words[k:])) in names for k in range(len(words)))


@dataclass(frozen=True)
class _Attribution:
    end: int  # sentence offset where the possessive or subject ends
    foreign: bool


def _attributions(s: str, concepts: list[_ConceptMention], names: frozenset[str]) -> list[_Attribution]:
    """Each possessive ("Microsoft's") and subject of a reporting verb
    ("Alphabet reported"), in sentence order, with whether it names a company
    other than the chat's. Lower-case, period and concept words name no one."""
    tokens = list(_TOKEN_RE.finditer(s))

    def joined(k: int) -> bool:  # tokens k and k+1 are in one phrase
        return not _BREAK_RE.search(s[tokens[k].end():tokens[k + 1].start()])

    def in_concept(k: int) -> bool:
        return any(c.start <= tokens[k].start() and tokens[k].end() <= c.end for c in concepts)

    def whose(k: int, last: str) -> bool | None:
        """Foreign (True), the company (False) or no one (None): the phrase
        ending at token ``k``, whose last word is ``last``."""
        if last.lower().rstrip(".") in _SELF_WORDS:
            return False
        if not last[:1].isupper() or in_concept(k):
            return None
        words = [last]
        while k > 0 and joined(k - 1):
            k -= 1
            word = tokens[k][0]
            if in_concept(k) or not (word[:1].isupper() or word.lower() in _CONNECTORS):
                break
            words.insert(0, word)
        while words and words[0].lower() in _CONNECTORS:
            words.pop(0)
        if all(_neutral(w) for w in words):
            return None
        return not _is_self(words, names)

    found: list[_Attribution] = []
    for i, m in enumerate(tokens):
        word = m[0].replace("’", "'").rstrip(".")
        if possessive := _POSSESSIVE_RE.fullmatch(word):
            k, last = i, possessive["base"]
        elif word.lower() in _REPORT_VERBS and i > 0:
            k = i - 1
            while k > 0 and tokens[k][0].lower() in _AUXILIARIES and joined(k - 1) and joined(k):
                k -= 1
            if not joined(k):
                continue
            last = tokens[k][0]
        else:
            continue
        verdict = whose(k, last)
        if verdict is not None:
            found.append(_Attribution(tokens[k].end(), verdict))
    return found


def _foreign_before(attributions: list[_Attribution], anchor: int) -> bool:
    """Whether the nearest possessive or subject before ``anchor`` names
    another company."""
    before = [a for a in attributions if a.end <= anchor]
    return bool(before) and before[-1].foreign


def _cell_is_ours(cell: str, names: frozenset[str]) -> bool:
    """Whether a table label or header names nothing but periods, units,
    generic header words and the company itself ("FY2025", "Apple (AAPL)")."""
    cell = _UNITS_STATED_RE.sub(" ", cell)
    runs: list[list[str]] = [[]]
    previous = 0
    for m in _TOKEN_RE.finditer(cell):
        if _BREAK_RE.search(cell[previous:m.start()]):
            runs.append([])
        previous = m.end()
        word = m[0]
        if word.lower() in _CONNECTORS and runs[-1]:
            runs[-1].append(word)
        elif _neutral(word) or word.lower().rstrip(".") in _HEADER_WORDS:
            runs.append([])
        else:
            runs[-1].append(word)
    return all(not run or _is_self(run, names) for run in runs)


# ── Candidates: a figure with its concept and period, before any facts ──────


@dataclass(frozen=True)
class _Candidate:
    start: int  # absolute offsets of the figure text
    end: int
    key: str
    value: float  # signed as the answer states it
    unit: float
    loose_unit: float
    period: _Period | None  # None: the answer states no period


_SKIP = _Period("SKIP")
_AFTER_FIGURE_GLUE = frozenset({"in", "for", "during", "of", "the", "over"})
_DELTA_HEADER_RE = re.compile(
    r"change|yoy|growth|diff|variance|vs\.?|versus|increase|decrease|delta|Δ|%", re.IGNORECASE
)


def _blank(s: str, spans: Iterable[tuple[int, int]]) -> str:
    chars = list(s)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _figure_concept(s: str, fig: _Figure, figures: list[_Figure],
                    concepts: list[_ConceptMention], previous_key: str | None):
    """The concept mention that names ``fig``: right before it with only glue
    between ("revenue was $391B") or right after it ("$391B in revenue").
    ``(None, None)`` when there's none, two different ones or a blocked one."""
    others = [f for f in figures if f is not fig]

    def clear(lo: int, hi: int) -> bool:
        return not any(lo <= f.start < hi for f in others)

    before = [c for c in concepts if c.end <= fig.lead]
    after = [c for c in concepts if c.start >= fig.tail]
    prev = before[-1] if before else None
    nxt = after[0] if after else None
    prev_ok = prev is not None and clear(prev.end, fig.start) and _glue_only(s[prev.end:fig.lead], _GAP_GLUE, 12)
    next_ok = (nxt is not None and clear(fig.tail, nxt.start)
               and not re.search(r"[;,:.!?—–]", s[fig.tail:nxt.start])  # another clause
               and _glue_only(s[fig.tail:nxt.start], _FOLLOW_GLUE, 4))
    if prev_ok and next_ok and prev.key != nxt.key:
        return None, None
    chosen = prev if prev_ok else nxt if next_ok else None
    if chosen is None:
        # "net income of $112.0B, or $7.46 per diluted share"
        earlier = [f for f in others if f.tail <= fig.start]
        if (fig.per_share is not None and previous_key == "net_income" and earlier
                and _words(s[earlier[-1].tail:fig.start]) == ["or"]):
            return "eps", _ConceptMention(fig.start, fig.start, "eps", False)
        return None, None
    if chosen.blocked:
        return None, None
    return chosen.key, chosen


def _figure_fits(fig: _Figure, concept: _Concept, units_stated: bool) -> bool:
    """Per-share figures only name EPS, and dollar amounts only the rest."""
    if concept.per_share:
        if concept.cue_only:
            return fig.per_share is not None
        return fig.per_share is not None or (not fig.scaled and fig.value < 1e4)
    if fig.per_share is not None:
        return False
    if fig.scaled:
        return True
    # "$391,035" could be millions; "$391,035,000,000" can't.
    return fig.value >= 1e6 and not units_stated


def _eps_variant(key: str, per_share: str | None) -> str | None:
    if not CONCEPTS[key].per_share:
        return key
    if key == "earnings":
        key = "eps"
    if not per_share:
        return key
    wanted = f"eps_{per_share}"
    return wanted if key in ("eps", wanted) else None  # "basic EPS of $6 per diluted share"


def _pick_period(s: str, fig: _Figure, mention: _ConceptMention, mentions: list[_Mention],
                 figures: list[_Figure], context: _Period | None) -> _Period | None:
    """The period ``fig`` is for: the sentence's one period, else the one
    between the concept and the figure, right after the figure, or nearest
    before it. None when the sentence (and heading) states none."""
    if any(m.period.kind == "UNRESOLVED" for m in mentions):
        return _SKIP
    if not mentions:
        return _SKIP if context == _UNRESOLVED else context
    distinct = {m.period for m in mentions}
    if len(distinct) == 1:
        return next(iter(distinct))
    lo, hi = min(mention.start, fig.start), max(mention.end, fig.tail)
    inside = {m.period for m in mentions if m.start >= lo and m.end <= hi}
    if inside:
        return next(iter(inside)) if len(inside) == 1 else _SKIP
    others = [f for f in figures if f is not fig]
    for m in mentions:
        if (m.start >= fig.tail and not any(fig.tail <= f.start < m.start for f in others)
                and _glue_only(s[fig.tail:m.start], _AFTER_FIGURE_GLUE, 3)):
            return m.period  # "$391B in FY2024"
    before = [m for m in mentions if m.end <= lo and not any(m.end <= f.start < fig.start for f in others)]
    return before[-1].period if before else _SKIP


def _candidate(s: str, offset: int, fig: _Figure, key: str, mention: _ConceptMention,
               period: _Period | None, floor: int) -> _Candidate:
    hedged = (any(w in _HEDGES for w in _words(s[floor:fig.lead]))
              or re.search(r"[~≈]\s*$", s[:fig.lead]) is not None)
    negative = fig.negative or mention.negative
    return _Candidate(
        start=offset + fig.start, end=offset + fig.end, key=key,
        value=-fig.value if negative else fig.value,
        unit=fig.unit, loose_unit=fig.loose_unit if hedged else fig.unit, period=period,
    )


def _sentence_candidates(s: str, offset: int, context: _Period | None,
                         units_stated: bool, names: frozenset[str] | None) -> list[_Candidate]:
    """``names``: the company's own names (``_entity_key`` form), or None to
    keep other companies' figures too."""
    if _SENTENCE_SKIP_RE.search(s):
        return []
    figures = _figures(s)
    if not figures:
        return []
    concepts = _concept_mentions(s)
    attributions = _attributions(s, concepts, names) if names is not None else []
    mentions = _period_mentions(_blank(s, [(f.start, f.tail) for f in figures]))
    candidates: list[_Candidate] = []
    previous_key: str | None = None
    for i, fig in enumerate(figures):
        key, mention = _figure_concept(s, fig, figures, concepts, previous_key)
        previous_key = key
        if key is None or fig.skip or not _figure_fits(fig, CONCEPTS[key], units_stated):
            continue
        variant = _eps_variant(key, fig.per_share)
        if variant is None:
            continue
        if _foreign_before(attributions, min(mention.start, fig.lead)):
            continue  # "Microsoft's revenue was $245B", "Alphabet reported $350B in revenue"
        floor = max([f.tail for f in figures[:i]] + [c.end for c in concepts if c.end <= fig.lead] + [0])
        if any(w in _SKIP_BEFORE for w in _words(s[floor:fig.lead])[-2:]):
            continue  # "grew by $12B", "from $383B", "over $400B"
        until = figures[i + 1].start if i + 1 < len(figures) else len(s)
        if any(w in _SKIP_AFTER for w in _words(s[fig.tail:until])[:3]):
            continue  # "a $12B increase"
        period = _pick_period(s, fig, mention, mentions, figures, context)
        if period == _SKIP:
            continue
        candidates.append(_candidate(s, offset, fig, variant, mention, period, floor))
    return candidates


# ── Markdown tables ──────────────────────────────────────────────────────────

_SEPARATOR_RE = re.compile(r"\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*")


def _cells(line: str) -> list[tuple[int, str]]:
    """(offset in line, text) of each cell of a ``| a | b |`` row."""
    pipes = [i for i, ch in enumerate(line) if ch == "|"]
    if line.rstrip().endswith("|") and len(pipes) > 1:
        bounds = pipes
    else:
        bounds = pipes + [len(line)]
    return [(a + 1, line[a + 1:b]) for a, b in zip(bounds, bounds[1:])]


def _one_concept(cell: str) -> _ConceptMention | None | bool:
    """The cell's single concept mention; None if it names none, False if it
    names more than one, a blocked one, or has other words besides."""
    concepts = _concept_mentions(cell)
    if not concepts:
        return None
    if len(concepts) > 1 or concepts[0].blocked:
        return False
    c = concepts[0]
    rest = _UNITS_STATED_RE.sub(" ", cell[:c.start] + " " + cell[c.end:])
    if not all(w in _GAP_GLUE or w in _QUALIFIER_OK or _is_period_word(w) for w in _words(rest)):
        return False
    return c


def _cell_period(*cells: str) -> _Period | None:
    """The first cell's one period (else the next cell's); _SKIP when one is
    unresolvable or names several."""
    for cell in cells:
        periods = {m.period for m in _period_mentions(cell)}
        if _UNRESOLVED in periods or len(periods) > 1:
            return _SKIP
        if periods:
            return periods.pop()
    return None


def _table_candidates(rows: list[tuple[int, str]], context: _Period | None,
                      units_stated: bool, names: frozenset[str] | None) -> list[_Candidate]:
    """A row label (or column header) names the concept; the column header
    (or row label, or the heading above) names the period, and nothing else
    but the company itself."""
    header = _cells(rows[0][1])
    body = rows[2:] if len(rows) > 1 and _SEPARATOR_RE.fullmatch(rows[1][1]) else rows[1:]
    candidates: list[_Candidate] = []
    for offset, line in body:
        cells = _cells(line)
        if len(cells) < 2:
            continue
        label = cells[0][1]
        for column, (cell_offset, cell) in enumerate(cells[1:], start=1):
            figures = _figures(cell)
            if len(figures) != 1 or figures[0].skip:
                continue
            fig = figures[0]
            rest = cell[:fig.lead] + " " + cell[fig.tail:]
            if not all(w in _GAP_GLUE or _is_period_word(w) for w in _words(rest)):
                continue  # "$391.0B (+2%)"
            head = header[column][1] if column < len(header) else ""
            if _SENTENCE_SKIP_RE.search(label) or _SENTENCE_SKIP_RE.search(head) or _DELTA_HEADER_RE.search(head):
                continue
            row_concept = _one_concept(label)
            if row_concept is False:
                continue
            if row_concept is not None:
                mention, period, other = row_concept, _cell_period(head, label), head
            else:
                mention = _one_concept(head)
                if not mention:
                    continue
                period, other = _cell_period(label, head), label
            if names is not None and not _cell_is_ours(other, names):
                continue  # "| Microsoft | $245.1B |" under "Revenue (FY2025)"
            if period is None:
                if context == _UNRESOLVED:
                    continue
                period = context
                if period is None and sum(bool(_figures(c)) for _, c in cells[1:]) > 1:
                    continue  # several undated columns: which is which?
            if period == _SKIP:
                continue
            units = units_stated or bool(_UNITS_STATED_RE.search(label + head))
            if not _figure_fits(fig, CONCEPTS[mention.key], units):
                continue
            key = _eps_variant(mention.key, fig.per_share)
            if key is None:
                continue
            candidates.append(_candidate(cell, offset + cell_offset, fig, key, mention, period, 0))
    return candidates


# ── Lines, sentences and headings ────────────────────────────────────────────

_ABBREVIATIONS = frozenset("vs inc corp co ltd approx est e.g i.e u.s no mr ms dr jr st fig".split())
_LIST_ITEM_RE = re.compile(r"\s*(?:[-*+•]|\d+[.)])\s+")
_HEADING_RE = re.compile(r"\s*(#{1,6})\s")
_BOLD_LINE_RE = re.compile(r"\s*(?:\*\*|__)[^*_]+(?:\*\*|__)\s*:?\s*$")


def _mask_code(text: str) -> str:
    """``text`` with code blocks and spans blanked (same length)."""
    chars = list(text)
    for m in re.finditer(r"```.*?(?:```|\Z)|`[^`\n]+`", text, re.DOTALL):
        for i in range(m.start(), m.end()):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _sentences(line: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r"[.!?]+(?=\s)", line):
        word = re.search(r"([A-Za-z.]+)$", line[:m.start()])
        if word and word[1].lower().strip(".") in _ABBREVIATIONS:
            continue
        spans.append((start, m.end()))
        start = m.end()
    spans.append((start, len(line)))
    return [(a, b) for a, b in spans if line[a:b].strip()]


def _heading_level(line: str) -> float | None:
    """Scope of a line's period over the lines below it: markdown headings
    1-6, a bold-only line 6.5, an intro line ending in ':' 7."""
    if m := _HEADING_RE.match(line):
        return float(len(m[1]))
    if _LIST_ITEM_RE.match(line):
        return None
    if _BOLD_LINE_RE.match(line):
        return 6.5
    if line.rstrip().rstrip("*_ ").endswith(":"):
        return 7.0
    return None


def _candidates(text: str, names: frozenset[str] | None) -> list[_Candidate]:
    masked = _mask_code(text)
    units_stated = bool(_UNITS_STATED_RE.search(masked))
    lines, offset = [], 0
    for line in masked.split("\n"):
        lines.append((offset, line))
        offset += len(line) + 1

    scopes: list[tuple[float, _Period]] = []  # (heading level, period) in force
    candidates: list[_Candidate] = []
    i = 0
    while i < len(lines):
        offset, line = lines[i]
        if line.lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j][1].lstrip().startswith("|"):
                j += 1
            context = scopes[-1][1] if scopes else None
            candidates.extend(_table_candidates(lines[i:j], context, units_stated, names))
            i = j
            continue
        level = _heading_level(line)
        if level is None and line.strip() and not _LIST_ITEM_RE.match(line):
            scopes = [sc for sc in scopes if sc[0] < 7]  # a paragraph ends an intro's list
        context = scopes[-1][1] if scopes else None
        for start, end in _sentences(line):
            candidates.extend(
                _sentence_candidates(line[start:end], offset + start, context, units_stated, names)
            )
        if level is not None:
            scopes = [sc for sc in scopes if sc[0] < level]
            figures = _figures(line)
            periods = {m.period for m in _period_mentions(_blank(line, [(f.start, f.tail) for f in figures]))}
            if periods:
                scopes.append((level, periods.pop() if len(periods) == 1 else _UNRESOLVED))
        i += 1
    return candidates


def has_candidates(text: str) -> bool:
    """Whether ``text`` has any figure ``check_figures`` would look up, for
    some company (whose names aren't known before the facts load)."""
    return bool(_candidates(text, None))


# ── Facts and verdicts ───────────────────────────────────────────────────────


def _free_cash_flow_facts(facts: Iterable[StatementFact]) -> list[StatementFact]:
    """Operating cash flow less capital expenditures (presented negative),
    per filing and period that reports both."""
    ocf: dict[tuple[str, str], StatementFact] = {}
    capex: dict[tuple[str, str], StatementFact] = {}
    for f in facts:
        where = (f.accession, f.fiscal_period)
        if f.concept in _OCF:
            ocf.setdefault(where, f)
        elif f.concept in _CAPEX:
            known = capex.get(where)
            if known is None or _CAPEX.index(f.concept) < _CAPEX.index(known.concept):
                capex[where] = f
    return [
        StatementFact(
            statement="cashflow", concept=FREE_CASH_FLOW, label=FREE_CASH_FLOW_LABEL,
            period_end=o.period_end, fiscal_period=o.fiscal_period,
            value=o.value - abs(capex[where].value), form=o.form, accession=o.accession,
        )
        for where, o in ocf.items() if where in capex
    ]


def _label_kind(label: str) -> str | None:
    if label.startswith("FY"):
        return "FY"
    if label.startswith("Q"):
        return "Q"
    if re.match(r"\d+M ", label):
        return "YTD"
    return None


@dataclass
class _Facts:
    facts: Sequence[StatementFact]
    by_concept: dict[str, list[StatementFact]] = field(default_factory=dict)
    calendar_year: bool = False  # the filer's fiscal year is the calendar year

    def __post_init__(self):
        everything = list(self.facts) + _free_cash_flow_facts(self.facts)
        for f in everything:
            self.by_concept.setdefault(f.concept, []).append(f)
        year_ends = [f.period_end for f in everything if f.fiscal_period.startswith("FY")]
        self.calendar_year = bool(year_ends) and all(
            e.month == 12 or (e.month == 1 and e.day <= 7) for e in year_ends
        )

    def of(self, concepts: Iterable[str]) -> list[StatementFact]:
        return [f for c in concepts for f in self.by_concept.get(c, [])]


def _latest(ends: dict[str, date], kind: str, pattern: str | None = None) -> set[str]:
    labels = [lb for lb in ends if _label_kind(lb) == kind and (pattern is None or re.match(pattern, lb))]
    return {max(labels, key=lambda lb: ends[lb])} if labels else set()


def _labels(period: _Period | None, facts: list[StatementFact]) -> set[str] | None:
    """Fiscal-period labels ``period`` names among ``facts``; None when it
    can't be placed. No period: the latest of each kind (year, quarter, year
    to date)."""
    ends = {f.fiscal_period: f.period_end for f in facts}
    if period is None:
        return _latest(ends, "FY") | _latest(ends, "Q") | _latest(ends, "YTD")
    if period.kind == "FY":
        return {f"FY{period.year}"}
    if period.kind == "Q":
        if period.year is not None:
            return {f"Q{period.quarter} FY{period.year}"}
        return _latest(ends, "Q", rf"Q{period.quarter} ")
    if period.kind == "YTD":
        if period.year is not None:
            return {f"{period.months}M FY{period.year}"}
        return _latest(ends, "YTD", rf"{period.months}M " if period.months else None)
    if period.kind == "LATEST_Q":
        return _latest(ends, "Q")
    if period.kind == "LATEST_FY":
        return _latest(ends, "FY")
    if period.kind == "DATE":
        labels = {
            lb for lb, end in ends.items()
            if abs((end - period.end).days) <= 7 and period.date_kind in (None, _label_kind(lb))
        }
        return labels if len(labels) <= 1 else None
    return None


def _preferred(facts: list[StatementFact]) -> StatementFact:
    """The 10-K's fact first, then the latest period."""
    return min(facts, key=lambda f: (f.form != "10-K", -f.period_end.toordinal()))


def _judge(text: str, candidate: _Candidate, pool: _Facts) -> FigureCheck | None:
    concept = CONCEPTS[candidate.key]
    facts = pool.of(concept.concepts)
    if not facts:
        return None
    labels = _labels(candidate.period, facts)
    if not labels:
        return None
    facts = [f for f in facts if f.fiscal_period in labels]
    if not facts:
        return None

    def distance(f: StatementFact, signed: bool) -> float:
        if signed:
            return abs(candidate.value - f.value)
        return abs(abs(candidate.value) - abs(f.value))

    def slack(f: StatementFact) -> float:
        return REL_EPSILON * abs(f.value) + 1e-9

    verified = [f for f in facts if distance(f, concept.signed) <= 0.5 * candidate.unit + slack(f)]
    if verified:
        status, fact = "verified", _preferred(verified)
    else:
        period = candidate.period
        if period is None or not period.explicit or (period.calendar and not pool.calendar_year):
            return None  # no stated fiscal period: never flagged
        if any(distance(f, False) <= candidate.loose_unit + slack(f) for f in facts):
            return None  # rounding (or truncation) distance, or only the sign differs
        status, fact = "mismatch", _preferred(facts)
    return FigureCheck(
        text=text[candidate.start:candidate.end], start=candidate.start, end=candidate.end,
        status=status, concept=fact.concept, label=fact.label, fiscal_period=fact.fiscal_period,
        filing_value=fact.value, form=fact.form, accession=fact.accession,
    )


def check_figures(text: str, facts: Iterable[StatementFact], *,
                  entity_names: Collection[str] = ()) -> list[FigureCheck]:
    """Verified / mismatch checks for the statement figures in ``text``, in
    text order. Figures that can't be checked safely get none.

    ``entity_names`` are the company's own names (``company_names``); a
    figure attributed to any other company is left unchecked."""
    names = frozenset(key for key in map(_entity_key, entity_names) if key)
    candidates = _candidates(text, names)
    if not candidates:
        return []
    pool = _Facts(list(facts))
    checks = (_judge(text, c, pool) for c in candidates)
    return [c for c in checks if c is not None]
