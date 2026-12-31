"""Stage reference: the values of y and y_hat. The form they are compared in, and whether they differ.

``normalize`` puts a value in the form of its answer type: an option (binary, mcq, range,
time_series), a number (numeric), a date (timeframe), a name (entity). ``compare`` says how y differs
from y_hat:

  binary, mcq, range, time_series   the options differ: "y != y_hat"
  entity                            the names are not the same (``names``): "y != y_hat"
  numeric                           |y - y_hat| / |y_hat| > ``min_surprise`` (null: any difference):
                                    "y - y_hat = +12 (+8.5%)"
  timeframe                         more than ``timeframe_tolerance_days`` apart: "+9 days"
  multi, text                       no form to compare in: ``normalize`` gives None

Dates (``as_date``): a day as it is commonly written ("2025-03-08", "March 8, 2025", "8 Mar 2025", "by
June 30, 2025") or a quarter ("Q2 2025": its last day). A month without a day is a date only against a
y that is a quarter (``stated_date``).

Numbers: the unit belongs to the case, never to a statement. ``declared_unit`` reads it from the question
("in thousands of barrels", "how many million tons": 1,000, 1,000,000; else 1: y is the number itself; a
dataset can say otherwise, ``unit`` of contract.py). ``in_unit`` puts a stated number in it: one written
with a scale word ("$1.77 trillion") is the number itself and is divided by the unit; one written
without is in the unit already when it is below it ("150", of thousands of barrels) and the number
itself from the unit on ("150,000"). With the unit 1 nothing is rescaled. A range ("3.4%-3.6%", "$42.5 to
$45.5 billion", "between 3 and 5") is its middle: a dash after a number joins the two ends, elsewhere it is
a minus sign.

Names (``names``: same, unclear or different):
  same       the same key (accents, case, punctuation, a leading "the", "&" for "and" and a club's
             "FC" aside; ``SPELLINGS``: Labor and Labour; ``ALIASES``: UK and United Kingdom); the words of the shorter are in the longer, in its order, up to the same
             last word ("Verstappen", "John Mahama" and "John Dramani Mahama"; not "Manchester" and
             "Manchester City"), unless a word only the longer has makes it another name
             (``_MODIFIER``: "Guinea" and "Equatorial Guinea", "Milan" and "Inter Milan": unclear). The
             names of a case answer one question, so they are of one kind: "Canada" is not weighed
             against "Air Canada" there
  unclear    not the same by these rules, but they may be one name: all the words of one are in the
             other ("Muna", "Muna island"), each word is the other's or its beginning ("Man City",
             "Manchester City"; "J. Mahama"), one is the initials of the other ("PSG"), one is a
             list with a word of the other ("Kuwait and Bahrain", "Bahrain"), or the shorter is a
             common noun (``_GENERIC``: "Government", "Iran's government"). Such a pair is never
             called a deviation: the case leaves Task 2 (``name_unclear``, select.py and check.py)
  different  the rest ("Venus Williams", "Serena Williams")
``group_names`` gives every name stated for a case the fullest form it is the same as there, so that the
spellings of one name are counted together; a name that fits two fuller ones ("Williams") keeps its own.
"""

import calendar
import re
from datetime import date, datetime

from utils.normalize import day, name_key

OPTION_TYPES = ("binary", "mcq", "range", "time_series")
_NUMBER = re.compile(r"(?:\d[\d,]*\.?\d*|\.\d+)(?:e[-+]?\d+)?", re.I)
# what is before a negative number: "-0.2", "-$5", "$-5", "minus 0.2"; not the dash of "sub-3" or "4%-5%"
_MINUS = re.compile(r"(?:^\s*[-−–]\s?|(?<![\w%)])[-−–]|\b(?:minus|negative)\s*)(?:(?:US)?[$€£]\s?)?$", re.I)
# what is between the two ends of a range (after the scale word of the first)
_TO = re.compile(r"\s*(?:%|percent|per cent|percentage points?|basis points|bps|dollars|jobs)?\s*(?P<by>to|and|[-−–—])\s*"
                 r"(?P<minus>[-−–]|(?:minus|negative)\s)?\s*(?:(?:US)?[$€£])?\s*(?P<minus2>[-−–])?", re.I)
_BETWEEN = re.compile(r"\bbetween\s+(?:(?:US)?[$€£])?\s*$", re.I)
_QUARTER = re.compile(r"Q([1-4])\s+(\d{4})", re.I)
_MONTH_YEAR = re.compile(r"([A-Za-z]{3,9})\.?,?\s+(\d{4})")
_BEFORE_DATE = re.compile(r"^(?:by|on|before|until|around|about|early|late|mid)[\s-]+|^the\s+", re.I)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9,
          "trillion": 1e12, "tn": 1e12}


def _read(text: str, m: re.Match) -> tuple[float, float | None, int]:
    """(the number of the match without its sign, the scale of the word after it, where both end)."""
    word = re.match(r"\s*([a-z]+)", text[m.end():].lower())
    scale = _SCALE.get(word.group(1)) if word else None
    return float(m.group(0).replace(",", "")), scale, m.end() + (word.end() if scale else 0)


def scaled(text: str) -> tuple[float, bool] | None:
    """(the first number of ``text``, or the middle of the range it begins, scaled by a word after it:
    thousand, million, bn, ...; whether there was such a word). A scale written once, after the range,
    holds for both ends."""
    text = text or ""
    m = _NUMBER.search(text)
    if not m:
        return None
    value, scale, end = _read(text, m)
    if _MINUS.search(text[:m.start()]):
        value = -value
    other = _NUMBER.search(text, end)
    to = _TO.fullmatch(text, end, other.start()) if other else None
    if to and (to.group("by").lower() != "and" or _BETWEEN.search(text[:m.start()])):
        high, high_scale, _ = _read(text, other)
        if to.group("minus") or to.group("minus2"):
            high = -high
        scale = scale or high_scale
        return (value * (scale or 1) + high * (high_scale or scale or 1)) / 2, scale is not None
    return (value * scale, True) if scale else (value, False)


def number(text: str) -> float | None:
    n = scaled(text)
    return None if n is None else n[0]


_UNIT = re.compile(r"\b(?:in (?:US\$ ?|USD |\$ ?)?(thousand|million|billion|trillion)s?|"
                   r"how many (thousand|million|billion|trillion)s?)\b", re.I)


def declared_unit(question: str) -> float:
    """The unit the question asks its number in: 1,000 for "in thousands of ...", 1 when it names none."""
    m = _UNIT.search(question or "")
    return _SCALE[(m.group(1) or m.group(2)).lower()] if m else 1.0


def in_unit(text: str, unit: float) -> str | None:
    """A stated number in the unit of the case; None when ``text`` has no number."""
    n = scaled(text)
    if n is None:
        return None
    value, with_scale_word = n
    if unit != 1 and (with_scale_word or abs(value) >= unit):
        value /= unit
    return f"{value:.12g}"


# ── names ────────────────────────────────────────────────────────────────────

SAME, UNCLEAR, DIFFERENT = "same", "unclear", "different"
#: Spellings of one name that the rules below cannot tell are one (keys of ``name_key``; the first is used).
ALIASES = [
    ("united states", "us", "usa", "u s", "u s a", "united states of america", "america"),
    ("united kingdom", "uk", "u k", "britain", "great britain"),
    ("united arab emirates", "uae", "u a e", "emirates"),
    ("european union", "eu", "e u"),
    ("united nations", "un", "u n"),
    ("democratic republic of the congo", "drc", "dr congo", "democratic republic of congo", "congo kinshasa"),
    ("turkiye", "turkey"),
    ("czech republic", "czechia"),
    ("netherlands", "holland"),
    ("myanmar", "burma"),
    ("ivory coast", "cote d ivoire"),
    ("north korea", "dprk"),
    ("russia", "russian federation"),
    ("china", "people s republic of china", "prc"),
]
_ALIAS = {k: names_[0] for names_ in ALIASES for k in names_}
#: One word in two spellings.
SPELLINGS = {"labor": "labour", "defense": "defence", "center": "centre"}
#: What a club's name has or has not: "Liverpool FC", "FC Barcelona", "Arsenal F.C.".
_CLUB = re.compile(r"^(?:a?fc|cf|sc|a?f c) (?=\S)|(?<=\S) (?:a?fc|cf|sc|a?f c)$")
#: A word before a name that makes it another one: "Guinea" is not "Equatorial Guinea", "Milan" not "Inter Milan".
_MODIFIER = set("north northern south southern east eastern west western central new old upper lower great greater little "
                "equatorial papua inter ac real atletico athletic sporting dynamo saint st san santa".split())
_SMALL = {"of", "the", "and", "for", "de", "du", "la", "le", "in", "s"}
_LIST = re.compile(r",|/|&|\band\b", re.I)
_GENERIC = set("government ministry department office agency party court council committee commission university college "
               "school company group bank club team city state states province region county island islands airport "
               "river lake sea bay mountain united republic kingdom north south east west new national international "
               "army navy police forces church house".split())


def name_id(text: str) -> str:
    """The key of a name: two spellings the rules know as one have the same ("&" and "and", a club with
    and without "FC", ``SPELLINGS``, ``ALIASES``)."""
    key = _CLUB.sub(" ", name_key((text or "").replace("&", " and ")).removeprefix("the "))
    key = " ".join(SPELLINGS.get(w, w) for w in key.split())
    return _ALIAS.get(key, key)


def _in_order(short: list[str], long: list[str]) -> bool:
    words = iter(long)
    return all(w in words for w in short)


def names(a: str, b: str) -> str:
    """Are ``a`` and ``b`` one name? SAME, UNCLEAR or DIFFERENT."""
    ka, kb = name_id(a), name_id(b)
    if not ka or not kb:
        return DIFFERENT
    if ka == kb:
        return SAME
    short, long = sorted((ka.split(), kb.split()), key=len)
    shared = (set(short) & set(long)) - _SMALL
    if _LIST.search(a) or _LIST.search(b) or (len(short) == 1 and short[0] in _GENERIC):
        return UNCLEAR if shared else DIFFERENT
    if len(short) < len(long) and short[-1] == long[-1] and _in_order(short, long):
        return UNCLEAR if (set(long) - set(short)) & _MODIFIER else SAME
    if len(short) == 1 and len(long) > 1 and short[0] == "".join(w[0] for w in long if w not in _SMALL):
        return UNCLEAR
    if set(short) <= set(long):
        return UNCLEAR
    if len(short) == len(long) and all(x.startswith(y) or y.startswith(x) for x, y in zip(short, long)):
        return UNCLEAR
    return DIFFERENT


def group_names(stated: list[str]) -> dict[str, str]:
    """stated name -> the fullest form stated that it is the same as (its most frequent spelling)."""
    spellings: dict[str, list[str]] = {}
    for name in stated:
        spellings.setdefault(name_id(name), []).append(name)
    ids = [i for i in spellings if i]
    fuller = {i: [j for j in ids if len(j.split()) > len(i.split()) and names(i, j) == SAME] for i in ids}

    def fullest(i: str) -> set[str]:
        return {i} if not fuller[i] else {r for j in fuller[i] for r in fullest(j)}

    out = {}
    for i, written in spellings.items():
        top = fullest(i) if i else set()
        root = top.pop() if len(top) == 1 else i   # none or several fuller names: its own
        best = max(dict.fromkeys(spellings[root]), key=spellings[root].count)
        out.update(dict.fromkeys(written, best))
    return out


def quarter_end(year: int, quarter: int) -> str:
    return f"{year}-{('03-31', '06-30', '09-30', '12-31')[quarter - 1]}"


def as_date(text: str) -> str | None:
    q = _QUARTER.fullmatch((text or "").strip())
    if q:
        return quarter_end(int(q.group(2)), int(q.group(1)))
    d = day(text)
    if d:
        return d
    text = _BEFORE_DATE.sub("", (text or "").strip()).replace(",", " ").replace(".", " ")
    text = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", " ".join(text.split()))
    for f in ("%B %d %Y", "%d %B %Y", "%b %d %Y", "%d %b %Y"):
        try:
            return datetime.strptime(text, f).date().isoformat()
        except ValueError:
            pass
    return None


def month_end(text: str) -> str | None:
    """The last day of a month written with its year ("March 2025", "Mar. 2025"), else None."""
    m = _MONTH_YEAR.fullmatch(_BEFORE_DATE.sub("", (text or "").strip()))
    if not m:
        return None
    for f in ("%B %Y", "%b %Y"):
        try:
            first = datetime.strptime(f"{m.group(1)} {m.group(2)}", f).date()
        except ValueError:
            continue
        return f"{first.year}-{first.month:02d}-{calendar.monthrange(first.year, first.month)[1]}"
    return None


def stated_date(text: str, answer: str) -> str | None:
    """A stated date in the form of y. A month without a day ("March 2025") is a date only when y is a
    quarter (its quarter is then known); against a day it commits to none and is not used."""
    if _QUARTER.fullmatch((answer or "").strip()):
        return as_date(text) or month_end(text)
    return as_date(text)


def normalize(value: str, answer_type: str, options: list[str]) -> str | None:
    value = (value or "").strip()
    if not value:
        return None
    if answer_type in OPTION_TYPES:
        if not options:
            return None
        if value in options:   # the names below drop signs: "<5%" and ">5%" are one name
            return value
        keys = {name_key(o): o for o in options}
        k = name_key(value)
        if k in keys:
            return keys[k]
        if answer_type == "binary":
            yes = {"true": "yes", "will": "yes", "y": "yes", "false": "no", "won t": "no", "n": "no"}.get(k)
            if yes in keys:
                return keys[yes]
        words = k.split()
        hits = [o for kk, o in keys.items() if kk and (_within(kk.split(), words) or _within(words, kk.split()))]
        return hits[0] if len(hits) == 1 else None
    if answer_type == "numeric":
        n = number(value)
        return None if n is None else f"{n:.12g}"   # as ``in_unit`` writes it: y and y_hat in one precision
    if answer_type == "timeframe":
        return as_date(value)
    return value if answer_type == "entity" else None   # multi, text: no form y_hat can be compared in


def _within(part: list[str], whole: list[str]) -> bool:
    """Are the words of ``part`` in ``whole``, next to each other? ("no" is not in "north carolina")"""
    n = len(part)
    return bool(n) and any(whole[i:i + n] == part for i in range(len(whole) - n + 1))


def align(value: str, answer: str, answer_type: str) -> str:
    """A date against a quarter (answer "Q4 2023") becomes the last day of its quarter, as y is."""
    if answer_type == "timeframe" and _QUARTER.fullmatch((answer or "").strip()):
        return quarter_end(int(value[:4]), (int(value[5:7]) + 2) // 3)
    return value


def in_form(stated: str, answer: str, answer_type: str, options: list[str], unit: float = 1.0) -> str | None:
    """A stated value in the form and unit of y (``answer``: y as the dataset writes it); None when it has none."""
    if answer_type == "numeric":
        value = in_unit(stated, unit)
    elif answer_type == "timeframe":
        value = stated_date(stated, answer)
    else:
        value = normalize(stated, answer_type, options)
    return None if value is None else align(value, answer, answer_type)


def compare(y: str | None, y_hat: str, answer_type: str, cfg: dict) -> tuple[str | None, str | None]:
    """(how y differs from y_hat or None, the reason when they cannot be compared)."""
    if y is None:
        return None, "answer_not_comparable"
    if answer_type in OPTION_TYPES:
        return ("y != y_hat" if y != y_hat else None), None
    if answer_type == "entity":
        return ("y != y_hat" if names(y, y_hat) != SAME else None), None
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
