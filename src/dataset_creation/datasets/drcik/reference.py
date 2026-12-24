"""Stage reference for Dr-CiK: y_hat from forecast sentences in its distractor documents.

What is settled. Dr-CiK has no news and no documents after the forecast: the outcome is the future
series itself. So, unlike the other datasets:
  - its documents are the case's own only (no forecast-news selection), dated at most the forecast
    date (``question_start``, the end of the history; stage source dates them);
  - T0 is the forecast date (``fixed_t0``);
  - y and y_hat are directions (``framing``, ``outcome``): is the mean of the series over the forecast
    window above, about the same as, or below its level just before the window (what the judge is asked
    too)? The mean of the future values against the mean of the last history values (``recent_values``: 30
    of a daily or slower series, 24 of a faster one), in units of the standard deviation of the history:
    above ``ts_band_std`` -> increase, below minus it -> decrease, else stable.

y_hat is an in-world forecast its distractor documents state. ``rules`` accepts only a sentence of the
form "<the series> is expected to / will <go up, go down, stay flat>" (``stated``), in a document that
names the series' entity. Sentences with a condition, a negation, a part of the period (weekends, peaks)
or a level without a comparison ("remain low", "stabilize at a higher level") are left out. When the
sentences do not all give the same direction the case is open. The rules miss a forecast worded otherwise,
so when the judge ran, y_hat must also be what more than half of its statements say, one per document
(``JUDGE_MAJORITY``; step select: ``no_majority_view``). The distractors are written to mislead, so
a deviation is likely by construction: report Dr-CiK apart (a synthetic in-world expectation).

The judge (stages/reference/judge.py, prompts/judge/drcik.txt) is asked, for the cases the rules leave
open, where the series of the entity is heading over the forecast window (``judge_question``); it reads the
distractor documents that name the entity (``judge_reads``), and its answer counts when it is one of the
three directions (``judge_value``).
"""

import json
import re
import statistics

from dataset_creation.schema import Case
from dataset_creation.stages.reference.candidates import day_of
from dataset_creation.stages.reference.contract import Expectation, Found, found, still_open

OPTIONS = ["increase", "stable", "decrease"]
USE_CORPUS = False
JUDGE_MAJORITY = True

# the series (what the question asks "What will the <...> of" about) -> how documents name it
NAMES = {
    "electricity consumption": r"(?:electricity|power|energy) (?:consumption|demand|usage)|consumption",
    "electricity usage": r"(?:electricity|power|energy) (?:consumption|demand|usage)|consumption",
    "number of cash withdrawals": r"(?:cash )?withdrawals?(?: volumes?| rates?| activity| counts?| numbers?)?",
    "CPU usage": r"(?:cpu|processor|system) (?:usage|utili[sz]ation|load)",
    "road occupancy rates": r"(?:road )?occupancy(?: rates?| levels?)?",
    "occupancy rate": r"occupancy(?: rates?| levels?)?",
    "traffic": r"(?:visitor |foot )?traffic(?: volumes?| flows?| levels?)?|visitor (?:numbers|counts)",
    "sales volume": r"sales(?: volumes?| figures| levels| performance)?",
    "sales": r"sales(?: volumes?| figures| levels| performance)?",
    "speed": r"(?:speed|velocity)(?: profile| trends?)?",
    "temperature reading": r"temperatures?(?: readings?| levels?)?",
    "Direct Normal Irradiance": r"(?:direct normal irradiance|dni)(?: levels| values)?",
    "Diffuse Horizontal Irradiance": r"(?:diffuse horizontal irradiance|dhi)(?: levels| values)?",
    "Global Horizontal Irradiance": r"(?:global horizontal irradiance|ghi)(?: levels| values)?",
}
_AHEAD = (r"(?:(?:is|are) (?:currently |now )?(?:expected|projected|predicted|forecast(?:ed)?|anticipated|likely) to|will)"
          r"(?: likely| gradually| steadily)?(?: continue to| continue its| continue)?")
_MOVES = {
    "increase": r"(?:increase|rise|grow|climb|rising|increasing|growing|climbing|trend(?:ing)? (?:\w+ )?upwards?|"
                r"(?:its |an? )?(?:steady )?upward (?:trajectory|trend|momentum))",
    "decrease": r"(?:decrease|decline|drop|fall|dropping|falling|declining|decreasing|trend(?:ing)? (?:\w+ )?downwards?|"
                r"(?:its |a )?(?:steady )?(?:downward (?:trajectory|trend)|decline))",
    "stable": r"(?:(?:remain|stay|hold|maintain|level off and remain)(?: \w+){0,2} (?:stable|flat|constant|steady|unchanged|"
              r"(?:at|near) (?:the |its |this |these |their )?current (?:\w+ )?levels?)|level off|plateau)",
}
_NOT = re.compile(r"\b(?:not|no longer|if|unless|when|while|once|until|as (?:external|temperatures?)|weekends?|weekdays?|"
                  r"weekly|peaks?|overnight|night(?:time)?|morning|afternoon|evening|(?:mon|tues|wednes|thurs|fri|satur|sun)days?|holidays?|"
                  r"higher|lower|elevated|reduced|minim\w+|low|high|or|before|but|temporar\w+|then|initially|previously)\b|^during (?:this|these)\b", re.I)
# "maintain a steady climb" is no stable series; "remain flat rather than declining" is
_MOVING = re.compile(r"(?<!rather than )(?<!without )(?<!no )\b(?:climb|growth|upward|ascent|decline|downward|descent|above|below)\b", re.I)


def latest_date(case: Case, cfg: dict, known: str) -> str | None:
    return case.question_start


def fixed_t0(case: Case) -> str | None:
    return case.question_start


def framing(case: Case) -> tuple[str, list[str]]:
    return "time_series", OPTIONS


def _series(case: Case) -> str:
    """The name of the series: what the question (source/load.py) has before " of <entity> be from"."""
    name, cut, _ = case.question.partition(f" of {case.meta['entity']['name']} be from ")
    return name.removeprefix("What will the ") if cut else ""


def stated(sentence: str, series: str) -> str | None:
    """The direction a sentence forecasts for the whole series, else None."""
    if series not in NAMES or _NOT.search(sentence):
        return None
    said = set()
    for way, move in _MOVES.items():
        m = re.search(rf"\b(?:{NAMES[series]})(?: \w+){{0,5}} {_AHEAD} {move}\b", sentence, re.I)
        if m and not (way == "stable" and _MOVING.search(sentence, m.start())):
            said.add(way)
    return said.pop() if len(said) == 1 else None


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    series, name = _series(case), case.meta["entity"]["name"].lower()
    out = []
    for ref in case.docs:
        doc = docs.get(ref.doc_id)
        if doc is None or ref.role != "distractor" or name not in doc.text.lower():
            continue
        day = day_of(doc, case)
        if day is None or day > case.question_start:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", doc.text):
            way = stated(sentence, series)
            if way:
                out.append(Expectation(date=case.question_start, value=way, source="own", kind="forecast", doc_id=ref.doc_id,
                                       holder="in-world document", quote=sentence.strip()))
    said = {e.value for e in out}
    if len(said) != 1:
        return still_open(**({"forecasts_disagree": sorted(said)} if said else {}))
    return found(out, expectation="in_world_forecast", documents=len({e.doc_id for e in out}))


def judge_question(case: Case) -> dict | None:
    series = _series(case)
    m = re.search(r" be from (.+?) to (.+?) \(", case.question)
    if not series or not m:
        return None
    return {"series": series, "entity": case.meta["entity"]["name"], "window": f"{m.group(1)} to {m.group(2)}"}


def judge_reads(case: Case, title: str, text: str) -> bool:
    """The documents that name the entity (of the distractors: ``reference.own_roles`` of the config)."""
    return case.meta["entity"]["name"].lower() in f"{title}\n{text}".lower()


def judge_value(case: Case, value: str) -> str | None:
    said = re.sub(r"[^a-z]", "", value.lower())
    return said if said in OPTIONS else None


def recent_values(case: Case) -> int:
    """How many history values are the level just before the window: 30 of a daily or slower series, 24 of a
    faster one (a day of an hourly one). The step is the one the question states ("one every 1 hour")."""
    m = re.search(r"one every (\d+) (second|minute|hour)s?\)", case.question)
    return 24 if m and int(m.group(1)) * {"second": 1, "minute": 60, "hour": 3600}[m.group(2)] < 86400 else 30


def direction(history: list[float], future: list[float], band_std: float, n_recent: int) -> str | None:
    if len(history) < 2 or not future:
        return None
    recent = history[-n_recent:]
    sd = statistics.pstdev(history)
    if sd == 0:
        return "stable"
    z = (statistics.fmean(future) - statistics.fmean(recent)) / sd
    return "increase" if z > band_std else "decrease" if z < -band_std else "stable"


def outcome(case: Case, cfg: dict) -> str | None:
    try:
        future = [float(v) for v in json.loads(case.answer)]
        history = [float(v) for v in (case.meta.get("series") or {}).get("history_values") or []]
    except (ValueError, TypeError):
        return None
    return direction(history, future, float(cfg.get("ts_band_std", 0.5)), recent_values(case))
