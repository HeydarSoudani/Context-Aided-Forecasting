"""Stage reference, step check: the general rules every y_hat and T0 must meet, on the final case.

  no_deviation          y = y_hat: no miss to explain
  name_unclear          y and y_hat are names that may be one (``values.names``): no deviation can be
                        stated
  not_prevailing        y_hat is not the prevailing expectation of T0
  t0_after_outcome      T0 is not before the day the outcome became known (``min_gap_days``; a T0 the
                        dataset fixes, the end of the history, can be the same day: Dr-CiK has series
                        of seconds and minutes), or y_hat is dated after T0

  dates_conflict        a passage the judge read reports the outcome on T0 or before it, for a case the rules found: the
                        day the outcome became known is not certain

Step select already works by the first four, so a case that fails one of them here points to an error in a
dataset's rules or judge, not to a property of the case; it is excluded and counted all the same.
A case that passes gets its ``reference`` (y_hat) and ``deviation``, and what is recorded about its T0.

When the judge also read a case the rules found, what its statements say at T0 is recorded beside the
y_hat of the rules (``judge`` of the case's row in reference.jsonl: ``at_t0``, ``agrees``; None: no
statement then). Nothing is decided on it here: it is for the reader of the case's file. For Dr-CiK it always
agrees: step select kept only such cases (``JUDGE_MAJORITY``); its measure is ``vs_rules``.
"""

from dataset_creation.schema import Reference
from dataset_creation.stages.reference import select, values
from dataset_creation.stages.reference.select import Day
from dataset_creation.stages.reference.work import State
from utils.normalize import shift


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
        fixed = hooks.fixed_t0(w.case) is not None
        case, day, info = w.case, w.day, w.case.meta["reference"]
        e = day.expectation
        deviation, broken = check(day, w.days, case.t0, w.y, w.answer_type, w.known, cfg, fixed)
        reported = w.judge.info.get("outcome_reported_from") if w.judge is not None else None
        if not broken and not fixed and reported and reported <= case.t0:
            broken = "dates_conflict"
        if broken:
            case.t0 = None
            state.exclude(case, broken)
            continue
        case.deviation = deviation
        case.reference = Reference(value=day.value, kind=e.kind, doc_id=e.doc_id, quote=e.quote, date=e.date,
                                   probability=e.probability, source=e.source, holder=e.holder)
        info.update(support=round(day.support, 3) if day.support is not None else None, **hooks.report(case, case.t0, w.days, cfg))
        info["chain"] = "llm" if w.part == "judge" else "market" if e.kind == "market" else "record"
        if w.part == "judge":
            info["statements"] = day.statements
        if w.judge is not None and w.part == "rules":
            view, n = select.judge_view(w, case.t0, cfg, fixed)
            info["judge"].update(at_t0=view, statements_at_t0=n, agrees=None if view is None else values.compare(view, day.value, w.answer_type, cfg)[0] is None)
        state.kept.append(case)
        state.kept_works.append(w)
    state.steps["check"] = {"cases": len(state.chosen), "pass": len(state.kept)}
