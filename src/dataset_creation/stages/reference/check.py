"""Stage reference, step check: the general rules every y_hat and T0 must meet, on the final case.

  no_deviation          y = y_hat: no miss to explain
  not_prevailing        y_hat is not the prevailing expectation of T0
  t0_after_outcome      T0 is not before the day the outcome became known (``min_gap_days``; a T0 the
                        dataset fixes, the end of the history, can be the same day: Dr-CiK has series
                        of seconds and minutes), or y_hat is dated after T0

Step select already works by these rules, so a case that fails one here points to an error in a
dataset's rules or judge, not to a property of the case; it is excluded and counted all the same.
"""

from dataset_creation.stages.reference import values
from dataset_creation.stages.reference.hooks import shift
from dataset_creation.stages.reference.select import Day


def check(day: Day, days: list[Day], t0: str, y: str, answer_type: str, known: str, cfg: dict,
          fixed: bool) -> tuple[str | None, str | None]:
    """(how y differs from y_hat, None) or (None, the rule it breaks)."""
    e = day.expectation
    deviation, reason = values.compare(y, day.value, answer_type, cfg)
    if reason or not deviation or not day.wrong:
        return None, reason or "no_deviation"
    if e.value != day.value or day not in days:
        return None, "not_prevailing"
    if e.date > t0 or t0 > (known if fixed else shift(known, -int(cfg["min_gap_days"]))):
        return None, "t0_after_outcome"
    return deviation, None
