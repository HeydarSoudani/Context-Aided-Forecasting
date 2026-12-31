"""Stage questions, step check: the cases that clearly cannot be used for Task 2, rule-based, no LLM. Nothing is deleted: such a
case is marked (``Case.status``, ``Case.reason``), and the stages after leave it.

Something is wrong with the question itself (no use for Task 1 either). Each check returns a reason or None; all but ``no_answer``
and ``duplicate`` are saved as ``bad_question`` (schema.MERGED):
  - no question (``no_question``) or no answer (``no_answer``: a release may withhold it), or an answer that does not fit its
    type: Yes / No for binary, one of the options for mcq and range (when options are given), a JSON list of options for
    multi, a number for numeric, a JSON list for time_series;
  - no parseable resolution date T1, or the dataset's question date after T1;
  - the same question again (same normalised text, answer and T1; ``duplicate``): the first that passes the other checks counts.
    With another T1 it is another question under the same title (Forecast-Dojo: "Will Nvidia beat quarterly earnings?",
    asked every quarter).
A good question that cannot be a Task-2 case; it stays available for Task 1 (``unusable`` of the dataset, contract.py):
  - a market that never had a clear favourite that was wrong (``expectation_right_throughout``, ``no_prevailing_view``: the
    reasons of stage reference). Whether it was wrong long enough, and when, stage reference decides;
  - a question drawn from Polymarket that a person left out (``not_explainable``, ``same_event_as_another``) or has not looked at
    yet (``not_checked_yet``: pending): shared/question_checks.py.

Whether forecast-news has the days of a case: stage articles, which knows its T0.

Not required: a question date (stage reference sets T0) or documents.
"""

import json
import re
from collections import Counter
from typing import Callable

from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case
from dataset_creation.stages.questions import contract
from utils.normalize import day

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
    """Marks the cases that cannot be used; the exact reasons, counted."""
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


def said(cases: list[Case], reasons: Counter) -> str:
    """The line to print."""
    left = sum(c.kept for c in cases)
    return f"{left:,}/{len(cases):,} on the way to Task 2" + (f"; the others: {', '.join(f'{n:,} {r}' for r, n in reasons.most_common())}" if reasons else "")
