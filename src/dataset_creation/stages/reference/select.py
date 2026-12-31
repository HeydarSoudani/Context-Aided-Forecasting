"""Stage reference, step select: T0 and y_hat from the dated expectations of a case, the same way for
every dataset, whether the rules or the judge found them (``run``; a case that is not found leaves Task 2
here, with the dataset's reason, ``open``, ``waiting_for_llm``: it needs an LLM and none worked on it, or ``judge_failed``:
open, and some of its passages were not read). A case whose result of an earlier run is kept (``Work.saved``) gets that.

``days_of`` turns the expectations into a timeline of the prevailing expectation, one ``Day`` each:
  daily        the expectation of the day as it is (a market's favourite);
  statements   on each day with a statement, over those of the last ``view_days``: the answer most of
               them give (options, names; a tie: none that day) or their median (numbers, dates; the
               lower of the two middle ones: always a stated value).
``pick`` takes T0 among the days the prevailing expectation was wrong (not y): the one it was held
most strongly against y (``Day.against``), the latest of equal ones:
  daily        the day the source gave y the lowest probability;
  statements   the day it led y by the most statements; for numbers and dates, where nearly every
               forecast differs from y, the latest day.
A market is certain of a wrong favourite only when it held it: a day is taken when the favourite was wrong on it and on the
days before it, ``wrong_days_in_a_row`` calendar days in all. One day's jump of a price is not what people expected.
A dataset can also ask for a price the wrong favourite must have on T0 (``Found.min_favourite``; on the days before it, any
clear favourite will do): T0 is then chosen among the days that have it.
Before that (``comparable``) every value is put in the form of y: a number in the unit of the case
(``Work.unit``), the spellings of one name in its fullest form (``values.group_names``); what was stated
stays in ``Expectation.raw``. A day whose name may or may not be y (``values.names``: unclear) is not
taken as T0: nobody can say it was wrong.
y_hat is that day's expectation, quoted from its newest document. y only picks the day: a minority view
cannot be picked, and when the prevailing expectation was never wrong there is no miss to explain. With
a T0 the dataset fixes, that is the day, over all the statements up to it.

Reasons when there is none:
  value_not_comparable          no expected value has the form of y
  no_valid_t0                   no expectation is dated ``min_gap_days`` before the outcome was known
  wrong_too_briefly             a market whose favourite was never wrong for ``wrong_days_in_a_row`` days in a row
  t0_too_early                  it was wrong only on days more than ``days_before`` before the outcome was known (not with a
                                T0 the dataset fixes): too long before to say what made the difference
  weak_favourite                on none of the days left had the wrong favourite the price the dataset asks for
  no_prevailing_view            the sources are split on every day
  no_majority_view              the dataset asks for a majority (``JUDGE_MAJORITY``: Dr-CiK) and no answer, or
                                another one than the rules', has more than half of the judge's statements
  expectation_right_throughout  the prevailing expectation was y on every day
  name_unclear                  it was another name than y only on days its name may be y's
How strong the expectation was is recorded, and how many documents state it: a y_hat of the judge that rests on one is
marked ``single_statement``.

The measure of the judge (``versus``): for every case the rules found and the judge read, whether the
rules give a T0 or not, the days on which the judge's statements give the rules' expectation.
"""

import bisect
from collections import Counter
from dataclasses import dataclass

from dataset_creation.pipeline.context import WAITING
from dataset_creation.stages.reference import report, values
from dataset_creation.stages.reference.contract import FOUND, IMPOSSIBLE, OPEN, Expectation, Found
from dataset_creation.stages.reference.work import State
from utils.normalize import shift


@dataclass
class Day:
    date: str
    value: str | None              # the prevailing expectation (None: none)
    wrong: bool                    # it is not y
    against: float                 # how strongly it was held against y (only compared within a case)
    support: float | None          # its probability (daily), or its share of the statements
    expectation: Expectation       # the newest one that states it
    statements: int = 1            # how many documents state it


def comparable(expectations: list[Expectation], answer: str, answer_type: str, options: list[str],
               unit: float = 1.0) -> list[Expectation]:
    """The expectations with their value in y's form and unit; those that have none are left out.
    Always from the value as it was stated (``raw``): doing it twice changes nothing."""
    out, stated = [], []
    for e in expectations:
        if e.value is not None and e.wrong is None:
            if e.raw is None:
                e.raw = e.value
            if answer_type == "numeric":
                value = values.in_unit(e.raw, unit)
            elif answer_type == "timeframe":
                value = values.stated_date(e.raw, answer)
            else:
                value = values.normalize(e.raw, answer_type, options)
            if value is None:
                continue
            e.value = values.align(value, answer, answer_type)
            stated.append(e)
        out.append(e)
    if answer_type == "entity":
        full = values.group_names([e.value for e in stated])
        for e in stated:
            e.value = full[e.value]
    return out


def _view(stated: list[Expectation], day: str, answer_type: str, wrong) -> Day:
    """The prevailing expectation over ``stated``, as of ``day``."""
    if answer_type in ("numeric", "timeframe"):
        ranked = sorted((e.value for e in stated), key=float if answer_type == "numeric" else str)
        value, against = ranked[(len(ranked) - 1) // 2], 0.0
    else:
        votes = Counter(e.value for e in stated).most_common(2)
        value = None if len(votes) == 2 and votes[0][1] == votes[1][1] else votes[0][0]
        against = float(votes[0][1] - sum(not wrong(e.value) for e in stated))
    own = [e for e in stated if e.value == value] or stated
    return Day(day, value, value is not None and wrong(value), against,
               None if value is None else len(own) / len(stated),
               max(own, key=lambda e: (e.date, e.probability or 0)), len({e.doc_id for e in own}))


def days_of(found: Found, answer_type: str, wrong, cfg: dict, fixed: str | None = None) -> list[Day]:
    """``wrong(value)``: the value is not y."""
    es = sorted(found.expectations, key=lambda e: e.date)
    if found.daily:
        days = [Day(e.date, e.value, e.value is not None and (wrong(e.value) if e.wrong is None else e.wrong),
                    -(e.y_probability or 0.0), e.probability, e) for e in es]
        return days if fixed is None else [d for d in days if d.date <= fixed][-1:]
    es = [e for e in es if e.value is not None]
    if fixed is not None:
        es = [e for e in es if e.date <= fixed]
        return [_view(es, fixed, answer_type, wrong)] if es else []
    view = int(cfg["view_days"])
    return [_view([e for e in es if shift(t, -view) <= e.date <= t], t, answer_type, wrong)
            for t in sorted({e.date for e in es})]


def held(days: list[Day], n: int) -> list[Day]:
    """Those of ``days`` that end ``n`` calendar days in a row, all of them in ``days``."""
    dates = {d.date for d in days}
    return [d for d in days if all(shift(d.date, -k) in dates for k in range(1, n))]


def pick(found: Found, y: str, answer: str, answer_type: str, options: list[str], known: str, cfg: dict,
         fixed: str | None = None, unit: float = 1.0, earliest: str = "") -> tuple[Day | None, list[Day], str | None]:
    """(the day of T0, the timeline, the reason when there is none). ``known``: the day the outcome
    became known; ``answer``: y as the dataset writes it; ``unit``: the unit its number is in;
    ``earliest``: the first day that can be T0 (it does not hold for a ``fixed`` one)."""
    def wrong(value: str) -> bool:
        return values.compare(y, value, answer_type, cfg)[0] is not None

    es = comparable(found.expectations, answer, answer_type, options, unit)
    if not es:
        return None, [], "value_not_comparable"
    if fixed is None:
        es = [e for e in es if e.date <= shift(known, -int(cfg["min_gap_days"]))]
    days = days_of(Found(found.status, es, found.daily), answer_type, wrong, cfg, fixed) if es else []
    if not days:
        return None, [], "no_valid_t0"
    if all(d.value is None for d in days):
        return None, days, "no_prevailing_view"
    against = [d for d in days if d.wrong]
    if answer_type == "entity":
        clear = [d for d in against if values.names(y, d.value) != values.UNCLEAR]
        if against and not clear:
            return None, days, "name_unclear"
        against = clear
    if not against:
        return None, days, "expectation_right_throughout"
    if fixed is None:
        if found.daily and any(e.kind == "market" for e in es):
            against = held(against, int(cfg["wrong_days_in_a_row"]))
            if not against:
                return None, days, "wrong_too_briefly"
        against = [d for d in against if d.date >= earliest]
        if not against:
            return None, days, "t0_too_early"
        against = [d for d in against if (d.support or 0.0) >= found.min_favourite]
        if not against:
            return None, days, "weak_favourite"
    return max(against, key=lambda d: (d.against, d.date)), days, None


def judge_view(w, t0: str, cfg: dict, fixed: bool = False) -> tuple[str | None, int]:
    """(what the judge's statements of the last ``view_days`` say on ``t0``, how many they are), for a
    case the rules found. With a T0 the dataset fixes: all the statements up to it, as for y_hat."""
    first = "" if fixed else shift(t0, -int(cfg["view_days"]))
    es = [e for e in w.judge.expectations if first <= e.date <= t0]
    if not es:
        return None, 0
    _, days, _ = pick(Found(FOUND, es), w.y, w.case.answer, *w.framing, w.known, cfg, fixed=t0, unit=w.unit)
    return (days[-1].value if days else None), len(es)


def versus(w, cfg: dict, fixed: str | None) -> dict | None:
    """For a case the rules found and the judge read: on each day the judge's statements give a
    prevailing expectation, is it the one of the rules that day? {"days", "agree"}; None when no day
    has both. The rules' expectation of a day is their latest one of the last ``view_days``."""
    if not w.judge.expectations or not w.days:
        return None
    _, theirs, _ = pick(Found(FOUND, w.judge.expectations), w.y, w.case.answer, *w.framing, w.known, cfg, fixed, w.unit)
    dates = [d.date for d in w.days]
    n = agree = 0
    for d in theirs:
        k = bisect.bisect_right(dates, d.date) - 1
        if d.value is None or k < 0 or w.days[k].value is None or dates[k] < shift(d.date, -int(cfg["view_days"])):
            continue
        n += 1
        agree += values.compare(d.value, w.days[k].value, w.answer_type, cfg)[0] is None
    return {"days": n, "agree": agree} if n else None


def has_majority(w) -> bool:
    """Do more than half of the judge's statements say the same, for a case the rules found what they say?"""
    said = Counter(e.value for e in w.judge.expectations)
    if not said:
        return False
    value, n = said.most_common(1)[0]
    return 2 * n > said.total() and (w.part != "rules" or all(e.value == value for e in w.found.expectations))


def run(state: State) -> None:
    hooks, cfg = state.hooks, state.cfg
    for w in state.todo:
        case, r = w.case, w.found
        if w.saved is not None:
            report.apply(case, w.saved)
            w.part = w.saved["part"]
            continue
        # what the stage records of the case (report.row, report.case_view); the judge's own findings go under "judge"
        info = case.meta["reference"] = {"part": None if r.status == OPEN else w.part,
                                         **w.rules.info, "y": w.y, "known": w.known, "llm": w.llm}
        if w.filter:
            info["filter"] = w.filter
        if w.framing != (case.answer_type, case.options):   # compared in another form (Dr-CiK: a direction)
            info["compared_as"] = dict(zip(("answer_type", "options"), w.framing))
        if w.unit != 1:
            info["unit"] = w.unit
        if w.asked:   # the judge's question for the case and, when it ran, what it read (also when the rules decide)
            info["judge"] = {"question": w.asked[0], "answer_form": w.asked[1],
                             **({"statements": len(w.judge.expectations), **w.judge.info} if w.judge is not None else {})}
        if w.waiting:
            state.exclude(case, WAITING)
            continue
        if r.status != FOUND:
            state.exclude(case, r.reason if r.status == IMPOSSIBLE else "judge_failed" if r.info.get("failed") else "open")
            continue
        fixed = hooks.fixed_t0(case)
        w.day, w.days, reason = pick(r, w.y, case.answer, *w.framing, w.known, cfg, fixed, w.unit,
                                      earliest=shift(w.known, -int(cfg["days_before"])))
        info.update(days=len(w.days), wrong_days=sum(d.wrong for d in w.days),
                    timeline=[[d.date, d.value, None if d.support is None else round(d.support, 3), d.wrong] for d in w.days])
        if w.part == "rules" and w.judge is not None:   # also when the rules give no T0: the judge is measured on all
            seen = versus(w, cfg, fixed)
            if seen:
                info["judge"]["vs_rules"] = seen
        if hooks.JUDGE_MAJORITY and w.judge is not None:
            info["judge"]["votes"] = dict(Counter(e.value for e in w.judge.expectations).most_common())
            if not has_majority(w):   # some passages not read: they may have made one
                state.exclude(case, "judge_failed" if w.judge.info.get("failed") else "no_majority_view")
                continue
        if w.day is None:
            state.exclude(case, reason)
            continue
        case.t0 = fixed or w.day.date
        state.chosen.append(w)
    state.steps["select"] = {"cases": sum(w.saved is None for w in state.todo), "with_t0": len(state.chosen)}
