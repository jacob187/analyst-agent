"""What changed in a filing section since the previous filing of the same form.

Deterministic and LLM-free: ``section_changes`` compares two section texts
paragraph by paragraph, ``filing_changes`` runs it on the latest original
10-K / 10-Q section and the one before it, and ``format_changes`` renders the result as
bounded text for a model or a person to read.

Before comparing, both texts are normalised so that layout noise is no
change: whitespace and case are folded, page numbers are dropped (a line
marked "Page 12" or "- 12 -", or a bare number that is a paragraph of its
own), and paragraphs are compared as a multiset, so reordering is no
change. Paragraphs left unmatched on both sides are paired by word-level
``difflib.SequenceMatcher`` similarity; a pair at or above ``similarity`` is
one ``modified`` passage, the rest are ``added`` / ``removed``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Literal

from agents.sec_workflow.analysis_cache import get_retriever

# Form → items whose changes can be compared (risk factors and MD&A).
SECTION_CHANGE_ITEMS: dict[str, tuple[str, ...]] = {"10-K": ("1A", "7"), "10-Q": ("1A", "2")}

DEFAULT_LIMIT = 12_000
# Longest single passage ``format_changes`` prints before clipping it, so one
# long paragraph can't crowd out every other change.
_PASSAGE_CHARS = 1_500

_NUMBER = r"(?:\d{1,4}|(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))"
# A line marked as a page number wherever it is: "Page 12", "Page 12 of 80", "- 12 -".
_PAGE_MARK = re.compile(
    rf"\s*(?:page\s+{_NUMBER}(?:\s+of\s+\d{{1,4}})?|[-–—]\s*{_NUMBER}\s*[-–—])\s*",
    re.IGNORECASE,
)
# A bare number ("12", "iv"): a page number only as a paragraph of its own
# (a page break); inside a paragraph it is a figure.
_BARE_NUMBER = re.compile(rf"\s*{_NUMBER}\s*", re.IGNORECASE)
_BLANK_LINE = re.compile(r"\n\s*\n")
_WHITESPACE = re.compile(r"\s+")

# Process-wide diagnostics: ``stats["ratio"]`` counts full
# ``SequenceMatcher.ratio`` computations (approximate under concurrency).
stats: Counter[str] = Counter()


@dataclass(frozen=True)
class Modified:
    """A passage edited in place: its previous and current text and their
    word-level similarity (0–1)."""

    old: str
    new: str
    ratio: float


@dataclass(frozen=True)
class SectionChanges:
    added: list[str]
    removed: list[str]
    modified: list[Modified]


@dataclass(frozen=True)
class _Paragraph:
    text: str  # whitespace collapsed, case kept: what the caller sees
    key: str  # casefolded ``text``: what the comparison sees
    words: tuple[str, ...]
    distinct: frozenset[str]


def _paragraphs(text: str) -> list[_Paragraph]:
    """``text``'s paragraphs (blank-line separated; one per line when it has
    no blank lines), page numbers dropped, whitespace collapsed."""
    lines = [line for line in (text or "").splitlines() if not _PAGE_MARK.fullmatch(line)]
    body = "\n".join(lines)
    if _BLANK_LINE.search(body):
        blocks = [b for b in _BLANK_LINE.split(body) if not _BARE_NUMBER.fullmatch(b)]
    else:
        blocks = lines
    paragraphs = []
    for block in blocks:
        collapsed = _WHITESPACE.sub(" ", block).strip()
        if collapsed:
            key = collapsed.casefold()
            words = tuple(key.split(" "))
            paragraphs.append(_Paragraph(collapsed, key, words, frozenset(words)))
    return paragraphs


def _unmatched(paragraphs: list[_Paragraph], other: Counter[str]) -> list[_Paragraph]:
    """``paragraphs`` with no equal paragraph left in ``other`` (consumed)."""
    out = []
    for p in paragraphs:
        if other[p.key] > 0:
            other[p.key] -= 1
        else:
            out.append(p)
    return out


def _ratio_bound(a: _Paragraph, b: _Paragraph) -> float:
    """An upper bound on the word-level ``SequenceMatcher.ratio`` of ``a`` and
    ``b`` from set sizes alone: every distinct word of one that the other
    lacks leaves at least one of its words unmatched."""
    shared = len(a.distinct & b.distinct)
    matches = min(len(a.words) - len(a.distinct), len(b.words) - len(b.distinct)) + shared
    return 2 * matches / (len(a.words) + len(b.words))


def _pairs(removed: list[_Paragraph], added: list[_Paragraph], similarity: float):
    """``(ratio, removed index, added index)`` of every pair at or above
    ``similarity``, cheapest bounds first so most pairs never reach ``ratio``."""
    matcher = SequenceMatcher(autojunk=False)
    pairs = []
    ratios = 0
    for i, old in enumerate(removed):
        matcher.set_seq2(old.words)  # seq2 is the indexed side; index once per row
        for j, new in enumerate(added):
            if _ratio_bound(old, new) < similarity:
                continue
            matcher.set_seq1(new.words)
            if matcher.real_quick_ratio() < similarity or matcher.quick_ratio() < similarity:
                continue
            ratios += 1
            if (ratio := matcher.ratio()) >= similarity:
                pairs.append((ratio, i, j))
    stats["ratio"] += ratios
    return pairs


def section_changes(current: str, previous: str, *, similarity: float = 0.6) -> SectionChanges:
    """The passages ``current`` added, removed and modified relative to
    ``previous``. Whitespace, case, page numbers and paragraph order are
    not changes. An unmatched current paragraph whose word-level similarity to
    an unmatched previous one is at least ``similarity`` is one ``modified``
    passage (best pairs first, each paragraph in at most one pair)."""
    now, before = _paragraphs(current), _paragraphs(previous)
    added = _unmatched(now, Counter(p.key for p in before))
    removed = _unmatched(before, Counter(p.key for p in now))

    paired_old: set[int] = set()
    paired_new: dict[int, Modified] = {}
    for ratio, i, j in sorted(_pairs(removed, added, similarity), key=lambda p: (-p[0], p[1], p[2])):
        if i in paired_old or j in paired_new:
            continue
        paired_old.add(i)
        paired_new[j] = Modified(old=removed[i].text, new=added[j].text, ratio=round(ratio, 3))

    return SectionChanges(
        added=[p.text for j, p in enumerate(added) if j not in paired_new],
        removed=[p.text for i, p in enumerate(removed) if i not in paired_old],
        modified=[paired_new[j] for j in sorted(paired_new)],
    )


# ── Latest filing vs the one before it ───────────────────────────────────────


def _filing_ref(metadata: dict[str, Any] | None) -> dict[str, str] | None:
    if not metadata:
        return None
    return {k: metadata.get(k) for k in ("form", "filing_date", "accession")}


def _not_found(ticker, form, item, reason, current=None, previous=None) -> dict[str, Any]:
    return {
        "found": False,
        "reason": reason,
        "ticker": ticker,
        "form": form,
        "item": item,
        "current": current,
        "previous": previous,
        "added": [],
        "removed": [],
        "modified": [],
        "counts": {"added": 0, "removed": 0, "modified": 0},
    }


def filing_changes(ticker: str, form: Literal["10-K", "10-Q"], item: str) -> dict[str, Any]:
    """What changed in ``item`` of ``ticker``'s latest original ``form``
    since the original ``form`` filed before it. Amendments (``10-K/A``,
    ``10-Q/A``) are skipped on both sides: a Part III-only 10-K/A has no
    sections to compare, and a full refiling would compare with its own
    original.

    Keys: ``found``, ``reason`` (None when found), ``ticker``, ``form``,
    ``item``, ``current`` / ``previous`` (``{"form", "filing_date",
    "accession"}`` or None), ``added`` / ``removed`` (passages),
    ``modified`` (``{"old", "new"}``) and their ``counts``.

    Never raises for a missing previous filing or section, or for a form /
    item outside ``SECTION_CHANGE_ITEMS``: those return ``found: False`` with
    a ``reason``. An unknown company raises the ``ValueError``
    ``SECDataRetrieval`` raises. Blocking (edgartools): run it in a worker
    thread (``asyncio.to_thread``).
    """
    ticker = (ticker or "").strip().upper()
    item = (item or "").strip().upper()
    if form not in SECTION_CHANGE_ITEMS:
        valid = ", ".join(SECTION_CHANGE_ITEMS)
        return _not_found(ticker, form, item, f"Form '{form}' not supported; valid forms: {valid}")
    if item not in SECTION_CHANGE_ITEMS[form]:
        valid = ", ".join(SECTION_CHANGE_ITEMS[form])
        return _not_found(ticker, form, item, f"Item '{item}' not supported for {form}; valid items: {valid}")

    retriever = get_retriever(ticker)
    latest = retriever.get_original_section(form, item)
    current = _filing_ref(latest.get("metadata"))
    if not latest.get("found"):
        return _not_found(ticker, form, item, f"Latest {form}: {latest.get('text')}", current)

    earlier = retriever.get_previous_section(form, item)
    previous = _filing_ref(earlier.get("metadata"))
    if not earlier.get("found"):
        return _not_found(ticker, form, item, f"Previous {form}: {earlier.get('text')}", current, previous)
    if previous["accession"] == current["accession"]:
        # A refresh moved the latest filing between the two reads, so the
        # "previous" one is the filing just compared as current.
        return _not_found(
            ticker, form, item,
            f"The latest {form} changed while comparing; try again.", current, previous,
        )

    changes = section_changes(latest["text"], earlier["text"])
    return {
        "found": True,
        "reason": None,
        "ticker": ticker,
        "form": form,
        "item": item,
        "current": current,
        "previous": previous,
        "added": list(changes.added),
        "removed": list(changes.removed),
        "modified": [{"old": m.old, "new": m.new} for m in changes.modified],
        "counts": {
            "added": len(changes.added),
            "removed": len(changes.removed),
            "modified": len(changes.modified),
        },
    }


# ── Bounded text ─────────────────────────────────────────────────────────────


def _clip(text: str, chars: int) -> str:
    return text if len(text) <= chars else text[: max(chars - 1, 0)].rstrip() + "…"


# A modified passage too long to show whole is shown around its edit: up to
# ``_CONTEXT_CHARS`` of unchanged text on each side of up to ``_EDIT_CHARS``
# of the changed span, so Before and After differ whenever the passages do.
_CONTEXT_CHARS = 250
_EDIT_CHARS = 900
# How far the edit's start / end moves out to the nearest word boundary; a
# longer word is cut at the edit, so the shown span still starts with it.
_SNAP_CHARS = 40


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _edit_span(old: str, new: str) -> tuple[int, int]:
    """``(start, tail)``: ``old`` and ``new`` share their first ``start`` and
    last ``tail`` characters, with both ends at word boundaries when one is
    near, and everything between differs."""
    start = _common_prefix(old, new)
    tail = _common_prefix(old[start:][::-1], new[start:][::-1])
    word_start = old.rfind(" ", 0, start) + 1
    if start - word_start <= _SNAP_CHARS:
        start = word_start
    end = len(old) - tail
    word_end = old.find(" ", end)
    if word_end != -1 and word_end - end <= _SNAP_CHARS:
        tail = len(old) - word_end
    return start, tail


def _excerpt(text: str, start: int, tail: int) -> str:
    """``text`` cut to its span ``[start, len - tail)`` with context."""
    head, edit, rest = text[:start], text[start:len(text) - tail], text[len(text) - tail:]
    if len(head) > _CONTEXT_CHARS:
        head = head[-_CONTEXT_CHARS:]
        space = head.find(" ")
        head = "…" + (head[space + 1:] if 0 <= space < len(head) - 1 else head)
    if len(edit) > _EDIT_CHARS:
        edit = edit[:_EDIT_CHARS] + "…"
    if len(rest) > _CONTEXT_CHARS:
        rest = rest[:_CONTEXT_CHARS]
        space = rest.rfind(" ")
        rest = (rest[:space] if space > 0 else rest) + "…"
    return head + edit + rest


def _before_after(old: str, new: str) -> tuple[str, str]:
    """A modified passage's Before / After text: whole when both fit in
    ``_PASSAGE_CHARS``, else each cut to the edit with "…" marking what's
    left out."""
    if len(old) <= _PASSAGE_CHARS and len(new) <= _PASSAGE_CHARS:
        return old, new
    start, tail = _edit_span(old, new)
    return _excerpt(old, start, tail), _excerpt(new, start, tail)


def _describe(ref: dict[str, str]) -> str:
    return f"{ref['form']} filed {ref['filing_date']} (accession {ref['accession']})"


def _entries(result: dict[str, Any]) -> list[str]:
    entries = [
        "[Modified]\nBefore: {}\nAfter: {}".format(*_before_after(m["old"], m["new"]))
        for m in result["modified"]
    ]
    entries += [f"[Added] {_clip(p, _PASSAGE_CHARS)}" for p in result["added"]]
    entries += [f"[Removed] {_clip(p, _PASSAGE_CHARS)}" for p in result["removed"]]
    return entries


def format_changes(result: dict[str, Any], *, limit: int = DEFAULT_LIMIT) -> str:
    """``filing_changes``' result as text of at most ``limit`` characters.

    Always starts with both filings' form, filing date and accession and the
    full added / removed / modified counts. Passages follow (modified, then
    added, then removed, each clipped to a readable length; a long modified
    passage is cut to its edit with some context, so its Before and After
    always differ) until the limit;
    whatever doesn't fit is counted in a closing "N more changes not shown".
    A not-found result is its reason. ``limit`` never cuts the header or the
    footer: a limit smaller than both still returns them.
    """
    if not result.get("found"):
        return result["reason"]

    counts = result["counts"]
    header = "\n".join([
        f"Changes in {result['ticker']} {result['form']} Item {result['item']}",
        f"Current: {_describe(result['current'])}",
        f"Previous: {_describe(result['previous'])}",
        f"Changes: {counts['added']} added, {counts['removed']} removed, {counts['modified']} modified",
    ])
    entries = _entries(result)
    if not entries:
        return header + "\nNo changes."

    parts = [header]
    length = len(header)
    for entry in entries:
        after = len(entries) - len(parts)  # entries left once this one is shown
        # This entry fits if the footer counting the rest still fits after it.
        footer = 2 + len(_more(after)) if after else 0
        if length + 2 + len(entry) + footer > limit:
            break
        parts.append(entry)
        length += 2 + len(entry)
    left = len(entries) - (len(parts) - 1)
    return "\n\n".join(parts + ([_more(left)] if left else []))


def _more(n: int) -> str:
    return f"{n} more changes not shown"
