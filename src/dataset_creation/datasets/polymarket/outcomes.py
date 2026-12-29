"""The outcomes of an event by their labels: does one have a name, and are two of them next to each other on a scale?

``neighbours``: a favourite of "1.00-1.04" when it became "1.05-1.09", or of July 7 when it was July 9, was nearly right: there
is no miss to explain. Two outcomes are neighbours when
  - both are days or spans of days, fewer than ``NEAR_DAYS`` apart (as ``reference.timeframe_tolerance_days`` of the config);
  - both are numbers or ranges of numbers, with none of the event's other outcomes between them.
A label with any other word in it is a name, not a point on a scale: "25 bps cut" and "No change" are two decisions, and a
year or a month alone is not close to the next one.
"""

import re
from datetime import date

from dataset_creation.datasets.common import MONTHS

NEAR_DAYS = 3

#: Labels that say only that it was none of the listed ones, and the places Polymarket keeps free for a later name ("Person C").
_KIND = r"person|candidate|company|party|movie|film|album|song|artist|team|player|country|model|option|show|book|game|nominee"
_NO_NAME = re.compile(rf"(any )?others?|other ({_KIND})|another ({_KIND})|(the )?field|none|none of .*|no ?one|nobody|neither|({_KIND}) ([a-z]|\d+)|[\[\"]*placeholder ?\d*[\]\"]*", re.I)

_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9, "t": 1e12, "tn": 1e12, "trillion": 1e12}
_UNIT = r"%|k|thousand|mm|million|m|bn|billion|b|tn|trillion|t|[º°]\s?[cf]|\"|inches|in|¢|seats?|minutes?|hours?|days?"
_NUMBER = r"-?\d+(?:\.\d+)?"
_BELOW = r"<=?|≤|under|below|less than|fewer than|at most|up to"
_ABOVE = r">=?|≥|over|above|more than|at least"
_RANGE = re.compile(rf"(?:(?P<below>{_BELOW})|(?P<above>{_ABOVE})|between)?\s*(?P<a>{_NUMBER})\s*(?P<ua>{_UNIT})?"
                    rf"(?:\s*(?:-|to|and)\s*(?P<b>{_NUMBER})\s*(?P<ub>{_UNIT})?)?"
                    rf"\s*(?:(?P<more>\+|or (?:more|higher|above|over))|(?P<less>or (?:less|fewer|lower|below|under)))?\s*(?:{_UNIT})?")
_YEAR = re.compile(r"(19|20)\d\d")
_DAYS = re.compile(rf"(?P<m1>{MONTHS})\.? (?P<d1>\d{{1,2}})(?:st|nd|rd|th)?(?:\s*(?:-|to)\s*(?:(?P<m2>{MONTHS})\.? )?(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?)?"
                   r"(?:,? \d{4})?(?: or (?:earlier|later|before|after))?")


def named(label: str) -> bool:
    return _NO_NAME.fullmatch(label.strip()) is None


def _plain(label: str) -> str:
    text = re.sub(r"[–—−‑]", "-", label.strip().lower())
    return re.sub(r"(?<=\d),(?=\d{3})", "", re.sub(r"[$€£]", "", text))


def days(label: str) -> tuple[int, int] | None:
    """The first and the last day of a label such as "July 7" or "December 8-14", as days of a leap year."""
    m = _DAYS.fullmatch(_plain(label))
    if m is None:
        return None

    def of(month: str, day_: str) -> int:
        n = 1 + ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec").index(month[:3])
        return date(2024, n, int(day_)).timetuple().tm_yday
    try:
        first = of(m["m1"], m["d1"])
        return first, of(m["m2"] or m["m1"], m["d2"]) if m["d2"] else first
    except ValueError:   # no such day
        return None


def numbers(label: str) -> tuple[float, float] | None:
    """The lowest and the highest number of a label such as "7", "800 - 900m", "<2%" or "12+"."""
    text = _plain(label)
    m = _RANGE.fullmatch(text)
    if m is None or _YEAR.fullmatch(text):
        return None
    ua, ub = _SCALE.get(m["ua"] or "", 1), _SCALE.get(m["ub"] or "", 1)
    if m["b"] and not m["ua"]:
        ua = ub   # "800 - 900m"
    low = float(m["a"]) * ua
    high = float(m["b"]) * ub if m["b"] else low
    if m["below"] or m["less"]:
        return float("-inf"), high
    return (low, float("inf")) if m["above"] or m["more"] else (low, high)


def neighbours(one: str, other: str, labels: list[str]) -> bool:
    """``labels``: all the outcomes of the event."""
    a, b = days(one), days(other)
    if a and b:
        apart = max(a[0], b[0]) - min(a[1], b[1])
        return min(apart, 366 - apart) < NEAR_DAYS   # across the new year too
    a, b = numbers(one), numbers(other)
    if a is None or b is None:
        return False
    scale = sorted({n for n in map(numbers, labels) if n} | {a, b})
    return abs(scale.index(a) - scale.index(b)) <= 1
