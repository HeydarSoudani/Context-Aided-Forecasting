"""Stage reference: the values of y and y_hat. The form they are compared in, and whether they differ.

``normalize`` puts a value in the form of its answer type: an option (binary, mcq, range,
time_series), a number (numeric), a date (timeframe), a name (entity); ``align`` then puts a number or
date in the unit y is given in. ``compare`` says how y differs from y_hat:

  binary, mcq, range, time_series   the options differ: "y != y_hat"
  entity                            the names differ, accents, case and punctuation aside: "y != y_hat"
  numeric                           |y - y_hat| / |y_hat| > ``min_surprise`` (null: any difference):
                                    "y - y_hat = +12 (+8.5%)"
  timeframe                         more than ``timeframe_tolerance_days`` apart: "+9 days"
"""

import math
import re
import unicodedata
from datetime import date

from dataset_creation.datasets.common import day

OPTION_TYPES = ("binary", "mcq", "range", "time_series")
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:e[-+]?\d+)?", re.I)
_QUARTER = re.compile(r"Q([1-4])\s+(\d{4})", re.I)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9,
          "trillion": 1e12, "tn": 1e12}


def name_key(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def number(text: str) -> float | None:
    """The first number of ``text``, scaled by a word after it (thousand, million, bn, ...)."""
    m = _NUMBER.search(text or "")
    if not m:
        return None
    try:
        value = float(m.group(0).replace(",", ""))
    except ValueError:
        return None
    word = re.match(r"\s*([a-z]+)", (text or "")[m.end():].lower())
    return value * _SCALE.get(word.group(1), 1.0) if word else value


def quarter_end(year: int, quarter: int) -> str:
    return f"{year}-{('03-31', '06-30', '09-30', '12-31')[quarter - 1]}"


def as_date(text: str) -> str | None:
    q = _QUARTER.fullmatch((text or "").strip())
    if q:
        return quarter_end(int(q.group(2)), int(q.group(1)))
    d = day(text)
    if d:
        return d
    from datetime import datetime
    for f in ("%B %d, %Y", "%B %d %Y", "%d %B %Y", "%b %d, %Y"):
        try:
            return datetime.strptime((text or "").strip(), f).date().isoformat()
        except ValueError:
            pass
    return None


def normalize(value: str, answer_type: str, options: list[str]) -> str | None:
    value = (value or "").strip()
    if not value:
        return None
    if answer_type in OPTION_TYPES:
        if not options:
            return None
        keys = {name_key(o): o for o in options}
        k = name_key(value)
        if k in keys:
            return keys[k]
        if answer_type == "binary":
            yes = {"true": "yes", "will": "yes", "y": "yes", "false": "no", "won t": "no", "n": "no"}.get(k)
            if yes in keys:
                return keys[yes]
        hits = [o for kk, o in keys.items() if kk and (kk in k or k in kk)]
        return hits[0] if len(hits) == 1 else None
    if answer_type == "numeric":
        n = number(value)
        return None if n is None else f"{n:g}"
    if answer_type == "timeframe":
        return as_date(value)
    return value


def align(value: str, answer: str, y: str, answer_type: str) -> str:
    """``value`` in the unit of the answer. A number about a power of 1,000 away from y is in another
    scale (y "1.8", in trillions, against 1.8e12): brought to y's. A date against a quarter
    (answer "Q4 2023") becomes the last day of its quarter, as y is."""
    if answer_type == "numeric" and float(y) and float(value) / float(y) > 0:
        k = round(math.log(float(value) / float(y), 1000))
        return f"{float(value) / 1000 ** k:.12g}" if k else value
    if answer_type == "timeframe" and _QUARTER.fullmatch((answer or "").strip()):
        return quarter_end(int(value[:4]), (int(value[5:7]) + 2) // 3)
    return value


def compare(y: str | None, y_hat: str, answer_type: str, cfg: dict) -> tuple[str | None, str | None]:
    """(how y differs from y_hat or None, the reason when they cannot be compared)."""
    if y is None:
        return None, "answer_not_comparable"
    if answer_type in OPTION_TYPES:
        return ("y != y_hat" if y != y_hat else None), None
    if answer_type == "entity":
        return ("y != y_hat" if name_key(y) != name_key(y_hat) else None), None
    if answer_type == "numeric":
        a, b = float(y), float(y_hat)
        if a == b:
            return None, None
        rel = abs(a - b) / abs(b) if b else float("inf")
        limit = cfg.get("min_surprise")
        if limit is not None and rel <= float(limit):
            return None, None
        return f"y - y_hat = {a - b:+g}" + (f" ({(a - b) / abs(b):+.1%})" if b else ""), None
    if answer_type == "timeframe":
        days = (date.fromisoformat(y) - date.fromisoformat(y_hat)).days
        if abs(days) <= int(cfg.get("timeframe_tolerance_days", 0)):
            return None, None
        return f"{days:+d} days", None
    return None, "answer_not_comparable"
