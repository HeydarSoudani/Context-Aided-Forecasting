"""Stage reference, step select: T0 and y_hat from the dated expectations of a case, the same way for
every dataset, whether the rules or the judge found them (``run``; a case that is not found leaves Task 2
here, with the dataset's reason, ``open``, ``waiting_for_llm``: it needs an LLM and none worked on it, or ``judge_failed``:
some of its passages were not read, and it is open or its chain too thin). A case whose result of an earlier run is kept
(``Work.saved``) gets that.

1. The chain (``chain``): one ``Day`` for every calendar day from the first expectation to ``min_gap_days`` before the outcome was
known, with the favourite, its share and the share of y. Only here does it matter where the expectations come from:
  records      (``Found.records``: a market's prices, a published forecast, a company's guidance) the newest one of the last
               ``view_days`` is what was expected; the shares are its probabilities, or 1 and 0 when it gives none
  statements   (of the judge) those of the last ``view_days``, one per document: the favourite is the answer most of them give, its
               share how many of them do. Fewer than ``MIN_DOCUMENTS`` different documents are no view. Of numbers and dates,
               where nearly every document has its own, it is their median (the lower of the two middle ones: always a stated
               value), and its share those that miss y on the same side as it
  A favourite has a share above ``CLEAR``; else the day has none. A share of documents is no probability: the case records which
  chain it has (``info.chain``: market, record or llm).

2. The decision (``pick``), the same for every chain. T0 is a day on which
  - the favourite was wrong (not y), on that day and those before it, ``wrong_days_in_a_row`` in all: one day's jump of a price,
    or one article, is not what people expected;
  - its share was at least ``MIN_FAVOURITE`` (on the days before it, any favourite will do);
  - it was at most ``days_before`` before the outcome was known.
Of these, the day y had its lowest share, the latest of equal ones. y_hat is the favourite of that day, quoted from the newest
source that states it, which can be from some days before T0. y only picks the day: a minority view cannot be picked, and when
the favourite was never wrong there is no miss to explain. With a T0 the dataset fixes (Dr-CiK), that is the one day, over all the
expectations up to it; the days in a row and ``days_before`` do not apply.

Before that (``comparable``) every value is put in the form of y: a number in the unit of the case
(``Work.unit``), the spellings of one name in its fullest form (``values.group_names``); what was stated
stays in ``Expectation.raw``. A day whose name may or may not be y (``values.names``: unclear) is not
taken as T0: nobody can say it was wrong.

Reasons when there is none:
  value_not_comparable          no expected value has the form of y
  no_valid_t0                   no expectation is dated ``min_gap_days`` before the outcome was known
  too_few_documents             on no day did ``MIN_DOCUMENTS`` documents say what was expected
  no_prevailing_view            no day has a favourite
  expectation_right_throughout  the favourite was y on every day that has one
  name_unclear                  it was another name than y only on days its name may be y's
  wrong_too_briefly             it was never wrong for ``wrong_days_in_a_row`` days in a row
  t0_too_early                  it was wrong only on days more than ``days_before`` before the outcome was known: too long before to
                                say what made the difference
  weak_favourite                on none of the days left had the wrong favourite a share of ``MIN_FAVOURITE``
  no_majority_view              Dr-CiK (``JUDGE_MAJORITY``): the judge's statements do not give the y_hat of the rules by the same measure
How strong the expectation was is recorded (``support``: the share), and how many documents are behind it (``statements``).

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
from dataset_creation.windows import days_between
from utils.normalize import shift

CLEAR = 0.5           # a favourite with a higher share has more than all the other answers together
MIN_FAVOURITE = 0.6   # the share of the wrong favourite on T0, whatever the source: that one at 0.53 does not come true is no surprise
MIN_DOCUMENTS = 2     # so many different documents, at least, are what people expected; copies count as one
THIN = ("too_few_documents", "no_prevailing_view", "weak_favourite")   # reasons that passages not read could change


@dataclass
class Day:
    date: str
    value: str | None              # the favourite (None: none)
    wrong: bool                    # it is not y
    y_share: float                 # the share of y
    support: float | None          # the share of the favourite
    expectation: Expectation       # the newest one that states it
    statements: int = 1            # how many documents are behind it
    thin: bool = False             # there is none because too few documents say anything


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


def _record(e: Expectation, day: str, wrong) -> Day:
    """The view of ``day`` from the newest record."""
    is_wrong = e.value is not None and (wrong(e.value) if e.wrong is None else e.wrong)
    y_share = e.y_probability if e.y_probability is not None else 0.0 if is_wrong else 1.0
    return Day(day, e.value, is_wrong, y_share, 1.0 if e.probability is None else e.probability, e)


def _view(stated: list[Expectation], day: str, y: str, answer_type: str, wrong) -> Day:
    """The view of ``day`` from the statements that count on it."""
    newest = max(stated, key=lambda e: e.date)
    right = [e for e in stated if not wrong(e.value)]
    y_share = len(right) / len(stated)
    if len({e.doc_id for e in stated}) < MIN_DOCUMENTS:
        return Day(day, None, False, y_share, None, newest, thin=True)
    if answer_type in ("numeric", "timeframe"):
        key = float if answer_type == "numeric" else str
        value = sorted((e.value for e in stated), key=key)[(len(stated) - 1) // 2]
        own = right if not wrong(value) else [e for e in stated if wrong(e.value) and (key(e.value) < key(y)) == (key(value) < key(y))]
    else:
        value = Counter(e.value for e in stated).most_common(1)[0][0]
        own = [e for e in stated if e.value == value]
    share = len(own) / len(stated)
    if share <= CLEAR:
        return Day(day, None, False, y_share, None, newest)
    return Day(day, value, wrong(value), y_share, share, max((e for e in own if e.value == value), key=lambda e: e.date), len({e.doc_id for e in own}))


def chain(found: Found, y: str, answer_type: str, wrong, cfg: dict, last: str, fixed: str | None = None) -> list[Day]:
    """What was expected on every day up to ``last`` (``fixed``: on that day only, over all the expectations up to it); a day with
    nothing in its last ``view_days`` is left out. ``wrong(value)``: the value is not y."""
    es = sorted((e for e in found.expectations if e.date <= (fixed or last) and (found.records or e.value is not None)), key=lambda e: e.date)
    if not es:
        return []
    dates, out = [e.date for e in es], []
    for day in [fixed] if fixed else days_between(dates[0], last):
        first = 0 if fixed else bisect.bisect_left(dates, shift(day, -int(cfg["view_days"])))
        now = es[first:bisect.bisect_right(dates, day)]
        if now:
            out.append(_record(now[-1], day, wrong) if found.records else _view(now, day, y, answer_type, wrong))
    return out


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
    days = chain(Found(found.status, es, found.records), y, answer_type, wrong, cfg, shift(known, -int(cfg["min_gap_days"])), fixed)
    if not days:
        return None, [], "no_valid_t0"
    if all(d.value is None for d in days):
        return None, days, "too_few_documents" if all(d.thin for d in days) else "no_prevailing_view"
    against = [d for d in days if d.wrong]
    if answer_type == "entity":
        clear = [d for d in against if values.names(y, d.value) != values.UNCLEAR]
        if against and not clear:
            return None, days, "name_unclear"
        against = clear
    if not against:
        return None, days, "expectation_right_throughout"
    if fixed is None:
        against = held(against, int(cfg["wrong_days_in_a_row"]))
        if not against:
            return None, days, "wrong_too_briefly"
        against = [d for d in against if d.date >= earliest]
        if not against:
            return None, days, "t0_too_early"
    against = [d for d in against if d.support >= MIN_FAVOURITE]
    if not against:
        return None, days, "weak_favourite"
    return max(against, key=lambda d: (-d.y_share, d.date)), days, None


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


def confirmed_by_judge(w, cfg: dict, fixed: str) -> bool:
    """Do the judge's statements give the y_hat of a case the rules found, with as many documents and as large a share as a y_hat of
    their own would need?"""
    _, days, _ = pick(Found(FOUND, w.judge.expectations), w.y, w.case.answer, *w.framing, w.known, cfg, fixed, w.unit)
    d = days[-1] if days else None
    return d is not None and d.value is not None and d.support >= MIN_FAVOURITE and all(e.value == d.value for e in w.found.expectations)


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
            if w.part == "rules" and not confirmed_by_judge(w, cfg, fixed):   # some passages not read: they may have
                state.exclude(case, "judge_failed" if w.judge.info.get("failed") else "no_majority_view")
                continue
        if w.day is None:
            state.exclude(case, "judge_failed" if reason in THIN and r.info.get("failed") else reason)
            continue
        case.t0 = fixed or w.day.date
        state.chosen.append(w)
    state.steps["select"] = {"cases": sum(w.saved is None for w in state.todo), "with_t0": len(state.chosen)}
