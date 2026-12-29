"""Stage questions, steps check and forecast-news of the filter: the cases that clearly cannot be used for Task 2, rule-based,
no LLM. Nothing is deleted: such a case is marked (``task2_excluded = "questions/<reason>"``), and the stages after leave it.

``run``, each check returns a reason or None:
  - no question (``no_question``) or no answer (``no_answer``: a release may withhold it), or an answer that does not fit its
    type: Yes / No for binary, one of the options for mcq and range (when options are given), a JSON list of options for
    multi, a number for numeric, a JSON list for time_series;
  - no parseable resolution date T1, or the dataset's question date after T1;
  - a market that never had a clear favourite that was wrong (``never_clearly_wrong``; asked of the dataset, ``unusable`` of
    contract.py). Whether it was wrong long enough, and when, stage reference decides;
  - the same question again (same normalised text, answer and T1; ``duplicate``): the first that passes the other checks counts.
    With another T1 it is another question under the same title (Forecast-Dojo: "Will Nvidia beat quarterly earnings?",
    asked every quarter).

``coverage``, once the days of forecast-news were asked for: ``outside_news``, when the repository has no day at all of those
before the outcome, or none of those after it. A day that was not downloaded yet does not count as missing here.

Not required: a question date (stage reference sets T0) or documents.
"""

import json
import re
from collections import Counter
from typing import Callable

from dataset_creation.external import forecast_news
from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case
from dataset_creation.stages.questions import contract
from dataset_creation.stages.questions.external import known_of
from dataset_creation.windows import Days
from utils.normalize import day, shift

Check = Callable[[Case], str | None]


def has_question(case: Case) -> str | None:
    return None if case.question.strip() else "no_question"


def answer_fits_type(case: Case) -> str | None:
    t, a = case.answer_type, case.answer.strip()
    if not a:
        return "no_answer"
    if t == "binary" and a.lower() not in ("yes", "no"):
        return "binary_answer_not_yes_no"
    if t in ("mcq", "range") and case.options and a not in case.options:
        return "answer_not_in_options"
    if t == "multi":
        try:
            chosen = json.loads(a)
        except ValueError:
            return "multi_answer_unparseable"
        if not isinstance(chosen, list) or not chosen or any(o not in case.options for o in chosen):
            return "answer_not_in_options"
    if t == "numeric":
        try:
            float(a.replace(",", ""))
        except ValueError:
            return "numeric_answer_unparseable"
    if t == "time_series":
        try:
            if not isinstance(json.loads(a), list):
                return "time_series_answer_unparseable"
        except ValueError:
            return "time_series_answer_unparseable"
    return None


def has_resolution_date(case: Case) -> str | None:
    return None if day(case.t1) else "no_resolution_date"


def start_not_after_resolution(case: Case) -> str | None:
    start, t1 = day(case.question_start), day(case.t1)
    if start and t1 and start > t1:
        return "question_start_after_t1"
    return None


CHECKS: list[Check] = [has_question, answer_fits_type, has_resolution_date, start_not_after_resolution]


def _key(case: Case) -> tuple[str, str, str | None]:
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    return norm(case.question), norm(case.answer), day(case.t1)


def run(ctx: StageContext, cases: list[Case]) -> Counter:
    """Marks the cases that cannot be used; the reasons, counted."""
    unusable, seen, reasons = contract.unusable(ctx.dataset), set(), Counter()
    for case in cases:
        reason = next((r for chk in CHECKS if (r := chk(case))), None)
        if reason is None and _key(case) in seen:
            reason = "duplicate"
        if reason is None:
            seen.add(_key(case))
            reason = unusable(case, ctx.cfg) if unusable else None
        if reason:
            ctx.exclude(case, reason)
            reasons[reason] += 1
    return reasons


def coverage(ctx: StageContext, cases: list[Case]) -> Counter:
    """Marks the cases forecast-news cannot serve. None of a dataset without news."""
    if not ctx.cfg["news"].get("use", True):
        return Counter()
    days, absent, reasons = Days.of(ctx.cfg["articles"]), forecast_news.absent_days(), Counter()
    for case in ctx.eligible(cases):
        known = known_of(case)
        spans = (shift(known, -days.before), shift(known, -1)), days.after_outcome(known)
        if any(all(d in absent for d in forecast_news.days_between(*span)) for span in spans):
            ctx.exclude(case, "outside_news")
            reasons["outside_news"] += 1
    return reasons


def said(cases: list[Case], reasons: Counter) -> str:
    """The line to print."""
    left = sum(c.task2_excluded is None for c in cases)
    return f"{left:,}/{len(cases):,} on the way to Task 2" + (
        f"; not: {', '.join(f'{n:,} {r}' for r, n in reasons.most_common())}" if reasons else "")
