"""Stage reference, step 4, t0: which verified expectation is y_hat, and so T0. Never looks at y.

An expectation can be y_hat when it is verified and confident:
  - its probability (a market price, stated odds) is at least ``min_confidence``, or, without one,
    its strength is "clear" (a firm expectation or a clear favourite: not "lean", not "split").

T0 is the date of the expectation's document. Without a T0 the dataset fixes (``hooks.fixed_t0``),
it must leave enough documents on both sides, counted over the case's documents (own ones with
text, and the articles stage corpus selected for it):
  pre(t)   documents dated in [t - pre_window_days, t - buffer_days]   (what stage relevance pools)
  post(t)  documents dated in [t, T1 + post_days]                       (where the causes show)
  and T1 - t of at least ``min_gap_days``.
Of the expectations that pass, the latest is y_hat: the most informed expectation that still
leaves room for causes. Ties: a market price first, then the dataset's own document, then a
selected article; then the higher probability. With a fixed T0 every confident expectation
qualifies, and a plan, guidance or forecast goes before other kinds, then the latest; the counts are
then only reported (before: dated up to T0, the dataset's documents available by design among them).

``normalize`` puts a value in the form it is compared in: an option (binary, mcq, range,
time_series), a number (numeric), a date (timeframe), a name (entity).
"""

import bisect
import re
import unicodedata
from datetime import date

from dataset_creation.datasets.common import day
from dataset_creation.stages.reference.hooks import shift

OPTION_TYPES = ("binary", "mcq", "range", "time_series")
SOURCE_RANK = {"market": 2, "own": 1, "corpus": 0}
PLANNED = {"plan", "guidance", "forecast", "consensus", "estimate", "market", "odds", "poll"}
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:e[-+]?\d+)?", re.I)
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


def as_date(text: str) -> str | None:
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


def confident(e: dict, min_confidence: float) -> bool:
    p = e.get("probability")
    if isinstance(p, (int, float)) and 0 <= p <= 1:
        return p >= min_confidence
    return e.get("strength") == "clear"


def counts(dates: list[str], t: str, t1: str, cfg: dict) -> tuple[int, int]:
    pre = bisect.bisect_right(dates, shift(t, -int(cfg["buffer_days"]))) - \
        bisect.bisect_left(dates, shift(t, -int(cfg["pre_window_days"])))
    post = bisect.bisect_right(dates, shift(t1, int(cfg["post_days"]))) - bisect.bisect_left(dates, t)
    return pre, post


def pick(case, options: list[dict], dates: list[str], cfg: dict, fixed: str | None) -> tuple[dict | None, dict]:
    """(y_hat or None, what happened) from the verified, confident expectations ``options``. Each
    has date, source, kind, probability; ``fixed``: the T0 the dataset sets."""
    info: dict = {"options": len(options)}
    if fixed:
        ranked = sorted(options, key=lambda e: (e.get("kind") in PLANNED, e["date"] or "",
                                                SOURCE_RANK.get(e["source"], 0), e.get("probability") or 0))
        if not ranked:
            return None, info
        best = ranked[-1]
        # the dataset's documents are available at its T0 by design: before = dated up to T0
        pre, post = bisect.bisect_right(dates, fixed), len(dates) - bisect.bisect_right(dates, fixed)
        info.update(t0=fixed, pre=pre, post=post, valid=len(ranked))
        return {**best, "t0": fixed}, info
    valid = []
    for e in options:
        t = e["date"]
        if not t or not case.t1 or (date.fromisoformat(case.t1) - date.fromisoformat(t)).days < cfg["min_gap_days"]:
            continue
        pre, post = counts(dates, t, case.t1, cfg)
        if pre >= cfg["min_pre_docs"] and post >= cfg["min_post_docs"]:
            valid.append({**e, "t0": t, "pre": pre, "post": post})
    info["valid"] = len(valid)
    if not valid:
        return None, info
    best = max(valid, key=lambda e: (e["t0"], SOURCE_RANK.get(e["source"], 0), e.get("probability") or 0))
    same_day = {e["normalized"] for e in valid if e["t0"] == best["t0"]}
    info.update(t0=best["t0"], pre=best["pre"], post=best["post"], disagree_same_day=len(same_day) > 1)
    return best, info
