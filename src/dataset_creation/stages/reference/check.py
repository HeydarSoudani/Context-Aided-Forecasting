"""Stage reference, step check: the general rules every y_hat and T0 must meet, on the final case.

  no_deviation          y = y_hat: no miss to explain
  name_unclear          y and y_hat are names that may be one (``values.names``): no deviation can be
                        stated
  not_prevailing        y_hat is not the prevailing expectation of T0
  t0_after_outcome      T0 is not before the day the outcome became known (``min_gap_days``; a T0 the
                        dataset fixes, the end of the history, can be the same day: Dr-CiK has series
                        of seconds and minutes), or y_hat is dated after T0

Step select already works by these rules, so a case that fails one here points to an error in a
dataset's rules or judge, not to a property of the case; it is excluded and counted all the same.
A case that passes gets its ``reference`` (y_hat) and ``deviation``, and what is recorded about its T0.

When the judge also read a case the rules found, what its statements say at T0 is recorded beside the
y_hat of the rules (``judge`` of the case's row in reference.jsonl: ``at_t0``, ``agrees``; None: no
statement then). Nothing is decided on it: it is for the reader of sample.jsonl.
"""

from dataset_creation.schema import Reference
from dataset_creation.stages.reference import select, values
from dataset_creation.stages.reference.contract import shift
from dataset_creation.stages.reference.select import Day
from dataset_creation.stages.reference.work import State
from utils import console


def check(day: Day, days: list[Day], t0: str, y: str, answer_type: str, known: str, cfg: dict,
          fixed: bool) -> tuple[str | None, str | None]:
    """(how y differs from y_hat, None) or (None, the rule it breaks)."""
    e = day.expectation
    deviation, reason = values.compare(y, day.value, answer_type, cfg)
    if reason or not deviation or not day.wrong:
        return None, reason or "no_deviation"
    if answer_type == "entity" and values.names(y, day.value) == values.UNCLEAR:
        return None, "name_unclear"
    if e.value != day.value or day not in days:
        return None, "not_prevailing"
    if e.date > t0 or t0 > (known if fixed else shift(known, -int(cfg["min_gap_days"]))):
        return None, "t0_after_outcome"
    return deviation, None


def run(state: State) -> None:
    hooks, cfg = state.hooks, state.cfg
    for w in state.chosen:
        case, day, info = w.case, w.day, w.case.meta["reference"]
        e = day.expectation
        deviation, broken = check(day, w.days, case.t0, w.y, w.answer_type, w.known, cfg, hooks.fixed_t0(case) is not None)
        if broken:
            console.detail(f"{case.case_id}  excluded: {broken}")
            case.t0 = None
            state.exclude(case, broken)
            continue
        case.deviation = deviation
        case.reference = Reference(value=day.value, kind=e.kind, doc_id=e.doc_id, quote=e.quote, date=e.date,
                                   probability=e.probability, source=e.source, holder=e.holder)
        pre, post = select.counts(state.dates[case.case_id], case.t0, case.t1 or w.known, cfg)
        info.update(support=round(day.support, 3) if day.support is not None else None,
                    pre=pre, post=post, **hooks.report(case, case.t0, w.days, cfg))
        said = ""
        if w.judge is not None and w.part == "rules":
            view, n = select.judge_view(w, case.t0, cfg)
            info["judge"].update(at_t0=view, statements_at_t0=n, agrees=None if view is None else values.compare(view, day.value, w.answer_type, cfg)[0] is None)
            said = f"; the judge at T0: {view if view is not None else 'no statement'}"
        console.detail(f"{case.case_id}  pass: y_hat {day.value}, y {w.y} ({deviation}){said}")
        state.kept.append(case)
    console.line(state.ctx.dataset, f"{len(state.kept):,}/{len(state.chosen):,} pass; excluded in all "
                 f"{dict(state.reasons.most_common()) or 'none'}")
