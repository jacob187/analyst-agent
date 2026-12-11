"""Fixed-size pages over a long text, so one filing section never floods a
client's context: each page says where the next one starts."""

from __future__ import annotations

from dataclasses import dataclass

PAGE_CHARS = 10_000


@dataclass(frozen=True)
class Page:
    text: str
    offset: int
    total_chars: int
    next_offset: int | None  # None on the last page


def page(text: str, offset: int = 0, size: int = PAGE_CHARS) -> Page:
    """The ``size``-character page of ``text`` starting at ``offset``.
    Joining every page from offset 0 along ``next_offset`` gives back
    ``text`` exactly. ValueError for an offset outside the text (0 is always
    valid, even for empty text)."""
    total = len(text)
    if offset < 0 or (offset > 0 and offset >= total):
        raise ValueError(
            f"offset {offset} is outside the section (0 to {max(total - 1, 0)}; "
            f"it has {total} characters)"
        )
    end = min(offset + size, total)
    return Page(text[offset:end], offset, total, end if end < total else None)
