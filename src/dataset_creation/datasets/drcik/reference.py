"""Stage reference for Dr-CiK: y_hat from what its distractor documents say is expected.

What is settled. Dr-CiK has no news and no documents after the forecast: the outcome is the future
series itself. So, unlike the other datasets:
  - its documents are the case's own only (no forecast-news selection), dated at most the forecast
    date (``question_start``, the end of the history; stage questions dates them);
  - T0 is the forecast date (``fixed_t0``);
  - y and y_hat are directions (``framing``, ``outcome``): is the mean of the series over the forecast
    window above, about the same as, or below its level just before the window (what the judge is asked
    too)? The mean of the future values against the mean of the last history values (``recent_values``: 30
    of a daily or slower series, 24 of a faster one): more than ``ts_change`` (20%) of it higher -> increase, lower ->
    decrease, else stable. Not in standard deviations of the history: one outlier in it would make every change look small.

y_hat is an in-world forecast its distractor documents state (``reference.own_roles`` of the config). There are no rules: the judge
(stages/reference/judge.py, prompts/judge/drcik.txt) reads these documents of every case, asked where the series of the entity is
heading over the forecast window (``judge_question``), and its answer counts when it is one of the three directions
(``judge_value``). Step select then works as for every dataset, on the one day T0 is: the statements of the last ``view_days``, its share and its
number of documents. The distractors are written to mislead, so a deviation is likely by construction: report Dr-CiK apart (a
synthetic in-world expectation).
"""

import json
import re
import statistics

from dataset_creation.schema import Case

OPTIONS = ["increase", "stable", "decrease"]


def latest_date(case: Case, cfg: dict, known: str) -> str | None:
    return case.question_start


def fixed_t0(case: Case) -> str | None:
    return case.question_start


def framing(case: Case) -> tuple[str, list[str]]:
    return "time_series", OPTIONS


def _series(case: Case) -> str:
    """The name of the series: what the question (questions.py) has before " of <entity> be from"."""
    name, cut, _ = case.question.partition(f" of {case.meta['entity']} be from ")
    return name.removeprefix("What will the ") if cut else ""


def judge_question(case: Case) -> dict | None:
    series = _series(case)
    m = re.search(r" be from (.+?) to (.+?) \(", case.question)
    if not series or not m:
        return None
    return {"series": series, "entity": case.meta["entity"], "window": f"{m.group(1)} to {m.group(2)}"}


def judge_value(case: Case, value: str) -> str | None:
    said = re.sub(r"[^a-z]", "", value.lower())
    return said if said in OPTIONS else None


def recent_values(case: Case) -> int:
    """How many history values are the level just before the window: 30 of a daily or slower series, 24 of a
    faster one (a day of an hourly one). The step is the one the question states ("one every 1 hour")."""
    m = re.search(r"one every (\d+) (second|minute|hour)s?\)", case.question)
    return 24 if m and int(m.group(1)) * {"second": 1, "minute": 60, "hour": 3600}[m.group(2)] < 86400 else 30


def direction(history: list[float], future: list[float], min_change: float, n_recent: int) -> str | None:
    """Where the mean of ``future`` is against that of the last ``n_recent`` values; ``min_change``: a share of the latter."""
    if not history or not future:
        return None
    level = statistics.fmean(history[-n_recent:])
    change = statistics.fmean(future) - level
    if abs(change) <= min_change * abs(level):
        return "stable"
    return "increase" if change > 0 else "decrease"


def outcome(case: Case, cfg: dict) -> str | None:
    try:
        future = [float(v) for v in json.loads(case.answer)]
        history = [float(v) for v in case.meta.get("history_values") or []]
    except (ValueError, TypeError):
        return None
    return direction(history, future, float(cfg["ts_change"]), recent_values(case))
