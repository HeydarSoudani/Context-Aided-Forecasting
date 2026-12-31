"""Stage reference, step check: the general rules every y_hat and T0 must meet, on the final case.

  no_deviation          y = y_hat: no miss to explain
  name_unclear          y and y_hat are names that may be one (``values.names``): no deviation can be
                        stated
  not_prevailing        y_hat is not the prevailing expectation of T0
  t0_after_outcome      T0 is not before the day the outcome became known (``min_gap_days``; a T0 the
                        dataset fixes, the end of the history, can be the same day: Dr-CiK has series
                        of seconds and minutes), or y_hat is dated after T0

Step select already works by these rules, so a case that breaks one here is an error in the code or in a dataset's rules, not a
property of the case: the run of the dataset stops and names every such case. A case that passes gets its ``reference`` (y_hat).
"""

from dataset_creation.schema import Reference
from dataset_creation.stages.reference import values
from dataset_creation.stages.reference.select import Day
from dataset_creation.stages.reference.work import State
from utils.normalize import shift


def check(day: Day, days: list[Day], t0: str, y: str, answer_type: str, known: str, cfg: dict, fixed: bool) -> str | None:
    """The rule it breaks, or None."""
    e = day.expectation
    deviation, reason = values.compare(y, day.value, answer_type, cfg)
    if reason or not deviation or not day.wrong:
        return reason or "no_deviation"
    if answer_type == "entity" and values.names(y, day.value) == values.UNCLEAR:
        return "name_unclear"
    if e.value != day.value or day not in days:
        return "not_prevailing"
    if e.date > t0 or t0 > (known if fixed else shift(known, -int(cfg["min_gap_days"]))):
        return "t0_after_outcome"
    return None


def run(state: State) -> None:
    hooks, cfg, broken = state.hooks, state.cfg, []
    for w in state.chosen:
        case, day = w.case, w.day
        rule = check(day, w.days, case.t0, w.y, w.answer_type, w.known, cfg, hooks.fixed_t0(case) is not None)
        if rule:
            broken.append(f"{case.case_id}: {rule} (y {w.y!r}, y_hat {day.value!r}, T0 {case.t0})")
            continue
        e, judged = day.expectation, w.part == "judge"
        support = day.support if judged else e.probability   # a forecast that gives no probability has none
        case.reference = Reference(value=day.value, kind=e.kind, doc_id=e.doc_id, quote=e.quote, date=e.date,
                                   support=None if support is None else round(support, 4), statements=day.statements if judged else None)
        state.kept.append(case)
        state.kept_works.append(w)
    if broken:
        raise RuntimeError("step check, y_hat or T0 breaks a rule step select works by (check.py):\n  " + "\n  ".join(broken))
    state.steps["check"] = {"cases": len(state.chosen), "pass": len(state.kept)}
