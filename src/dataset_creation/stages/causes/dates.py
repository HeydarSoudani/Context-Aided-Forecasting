"""Stage causes: does a statement name a day after T0? Steps select and develop ask the model what happened by T0; this
checks its answers against the dates in the text itself.

Read are a day ("May 27, 2024", "27 May", "2024-05-27"; without a year the one nearest to T0) and a month with its
year ("June 2024": after T0 when its first day is). A statement about a plan or a forecast may name a later date
and still have held by T0 ("The opening was scheduled for December 2024"): it is left alone (``AHEAD``).
"""

import re
from datetime import date

MONTHS = "January February March April May June July August September October November December".split()
_NAME = f"({'|'.join(MONTHS)})"
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_DAY = re.compile(rf"\b{_NAME} (\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (\d{{4}}))?")
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)? {_NAME}\b(?:,? (\d{{4}}))?")
_MONTH = re.compile(rf"\b{_NAME},? (\d{{4}})\b")
_BEFORE = re.compile(r"\b(?:before|prior to)(?: \S+){1,3}")   # "prior to May 27, 2024" says nothing of that day
AHEAD = re.compile(r"\b(plan\w*|scheduled|announc\w+|expect\w*|forecast\w*|predict\w*|project(?:ed|ions?)|due|agreed|"
                   r"will|would|deadline|set (?:to|for)|ahead of|upcoming|promis\w+|warn\w+|target\w*)\b", re.I)


def _day(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def days_named(text: str, t0: date) -> list[date]:
    found = [_day(int(y), int(m), int(d)) for y, m, d in _ISO.findall(text)]
    named = [(m, d, y) for m, d, y in _MONTH_DAY.findall(text)] + [(m, d, y) for d, m, y in _DAY_MONTH.findall(text)]
    for m, d, y in named:
        month = MONTHS.index(m) + 1
        near = [x for n in ([int(y)] if y else range(t0.year - 1, t0.year + 2)) if (x := _day(n, month, int(d)))]
        found.append(min(near, key=lambda x: abs(x - t0), default=None))
    found += [_day(int(y), MONTHS.index(m) + 1, 1) for m, y in _MONTH.findall(text)]
    return [d for d in found if d]


def after_t0(text: str, t0: str) -> str:
    """The latest day after T0 that the statement names as one on which something happened; "" when none."""
    start = date.fromisoformat(t0)
    late = [d for d in days_named(_BEFORE.sub(" ", text), start) if d > start]
    return max(late).isoformat() if late and not AHEAD.search(text) else ""


def later(when: str | None, t0: str) -> str:
    """The day or month the model gives a development ("2024-05-27", "2024-05"), when it is after T0; else ""."""
    m = re.fullmatch(r"(\d{4})-(\d{2})(?:-(\d{2}))?", (when or "").strip())
    day = m and _day(int(m[1]), int(m[2]), int(m[3] or 1))
    return day.isoformat() if day and day > date.fromisoformat(t0) else ""
