"""Stage reference, step select: T0 and y_hat from the dated expectations of a case, the same way for
every dataset, whether the rules or the judge found them (``run``; a case that is not found leaves Task 2
here, with the dataset's reason or ``open``).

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
  no_prevailing_view            the sources are split on every day
  expectation_right_throughout  the prevailing expectation was y on every day
  name_unclear                  it was another name than y only on days its name may be y's
No thresholds: how strong the expectation was and the documents around T0 are recorded for stage filter.

The measure of the judge (``versus``): for every case the rules found and the judge read, whether the
rules give a T0 or not, the days on which the judge's statements give the rules' expectation.
"""

import bisect
from collections import Counter
from dataclasses import dataclass

from dataset_creation.stages.reference import values
from dataset_creation.stages.reference.contract import FOUND, IMPOSSIBLE, OPEN, Expectation, Found, shift
from dataset_creation.stages.reference.work import State
from utils import console


@dataclass
class Day:
    date: str
    value: str | None              # the prevailing expectation (None: none)
    wrong: bool                    # it is not y
    against: float                 # how strongly it was held against y (only compared within a case)
    support: float | None          # its probability (daily), or its share of the statements
    expectation: Expectation       # the newest one that states it


def counts(dates: list[str], t0: str, t1: str, cfg: dict) -> tuple[int, int]:
    """The case's documents before and after T0."""
    pre = bisect.bisect_right(dates, shift(t0, -int(cfg["buffer_days"]))) - \
        bisect.bisect_left(dates, shift(t0, -int(cfg["pre_window_days"])))
    post = bisect.bisect_right(dates, shift(t1, int(cfg["post_days"]))) - bisect.bisect_left(dates, t0)
    return pre, post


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
               max(own, key=lambda e: (e.date, e.probability or 0)))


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


def pick(found: Found, y: str, answer: str, answer_type: str, options: list[str], known: str, cfg: dict,
         fixed: str | None = None, unit: float = 1.0) -> tuple[Day | None, list[Day], str | None]:
    """(the day of T0, the timeline, the reason when there is none). ``known``: the day the outcome
    became known; ``answer``: y as the dataset writes it; ``unit``: the unit its number is in."""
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
    return max(against, key=lambda d: (d.against, d.date)), days, None


def judge_view(w, t0: str, cfg: dict) -> tuple[str | None, int]:
    """(what the judge's statements of the last ``view_days`` say on ``t0``, how many they are), for a
    case the rules found."""
    es = [e for e in w.judge.expectations if shift(t0, -int(cfg["view_days"])) <= e.date <= t0]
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


def runs(days: list[Day], last: int = 6) -> str:
    """The timeline in a line: each stretch of days with the same prevailing expectation."""
    out: list[list] = []
    for d in days:
        if out and out[-1][0] == d.value:
            out[-1][2] = d.date
        else:
            out.append([d.value, d.date, d.date])
    said = [f"{v if v is not None else 'none'} {a}" + (f"..{b}" if b != a else "") for v, a, b in out[-last:]]
    return ("... " if len(out) > last else "") + ", ".join(said)


def run(state: State) -> None:
    hooks, cfg = state.hooks, state.cfg
    for w in state.todo:
        case, r = w.case, w.found
        # what reference.jsonl records of the case (report.row); the judge's own findings go under "judge"
        info = case.meta["reference"] = {"part": None if r.status == OPEN else w.part,
                                         **w.rules.info, "y": w.y, "known": w.known}
        if w.framing != (case.answer_type, case.options):   # compared in another form (Dr-CiK: a direction)
            info["compared_as"] = dict(zip(("answer_type", "options"), w.framing))
        if w.unit != 1:
            info["unit"] = w.unit
        if w.asked:   # the judge's target for the case and, when it ran, what it read (also when the rules decide)
            info["judge"] = {"target": w.asked[0], "answer_form": w.asked[1],
                             **({"statements": len(w.judge.expectations), **w.judge.info} if w.judge is not None else {})}
        if r.status != FOUND:
            console.detail(f"{case.case_id}  {r.status}" + (f": {r.reason}" if r.reason else ""))
            state.exclude(case, r.reason if r.status == IMPOSSIBLE else "open")
            continue
        fixed = hooks.fixed_t0(case)
        w.day, w.days, reason = pick(r, w.y, case.answer, *w.framing, w.known, cfg, fixed, w.unit)
        info.update(days=len(w.days), wrong_days=sum(d.wrong for d in w.days),
                    timeline=[[d.date, d.value, None if d.support is None else round(d.support, 3), d.wrong] for d in w.days])
        if w.part == "rules" and w.judge is not None:   # also when the rules give no T0: the judge is measured on all
            seen = versus(w, cfg, fixed)
            if seen:
                info["judge"]["vs_rules"] = seen
        if w.day is None:
            console.detail(f"{case.case_id}  no T0: {reason}" + (f"; y {w.y}; {runs(w.days)}" if w.days else ""))
            state.exclude(case, reason)
            continue
        case.t0 = fixed or w.day.date
        console.detail(f"{case.case_id}  T0 {case.t0}, y_hat {w.day.value}, y {w.y} ({w.part}); {runs(w.days)}")
        state.chosen.append(w)
    console.line(state.ctx.dataset, f"{len(state.chosen):,}/{len(state.todo):,} cases with T0 and y_hat")
