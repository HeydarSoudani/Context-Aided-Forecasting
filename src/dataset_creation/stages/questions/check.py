"""Stage questions, step 6, check: the validity checks, rule-based, no LLM.

Each check returns a removal reason or None. A case that fails one is valid for
neither task, so it is written to ``removed.jsonl`` and not to ``cases.jsonl``.

  - a question;
  - an answer that fits its type, when there is one: Yes / No for binary, one of the options for mcq and
    range (when options are given), a JSON list of options for multi, a number for numeric, a JSON
    list for time_series;
  - a parseable resolution date T1;
  - the dataset's question date not after T1;
  - duplicate questions (same normalised text, answer and T1) kept once. With another T1 it is another question under
    the same title (Forecast-Dojo: "Will Nvidia beat quarterly earnings?", asked every quarter).

A missing answer does not remove a case: a release may withhold the outcome of its
test cases while still giving their documents. Such a case is kept and taken out of
Task 2 (``task2_excluded = "questions/no_answer"``), which needs y to compare with ŷ.

Not required: a question date (stage reference sets T0) or documents (they can come
from the merged pool).
"""

import json
import re
from typing import Callable

from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case
from utils.normalize import day

Check = Callable[[Case], str | None]


def has_question(case: Case) -> str | None:
    return None if case.question.strip() else "no_question"


def answer_fits_type(case: Case) -> str | None:
    t, a = case.answer_type, case.answer.strip()
    if not a:  # withheld: the case is kept, see the module docstring
        return None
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


def split_valid(cases: list[Case]) -> tuple[list[Case], list[tuple[Case, str]]]:
    """(the valid cases, the removed ones with their reason)."""
    kept, removed, seen = [], [], set()
    for case in cases:
        reason = next((r for chk in CHECKS if (r := chk(case))), None)
        if reason is None and _key(case) in seen:
            reason = "duplicate"
        if reason:
            removed.append((case, reason))
            continue
        seen.add(_key(case))
        kept.append(case)
    return kept, removed


def run(ctx: StageContext, cases: list[Case]) -> tuple[list[Case], list[tuple[Case, str]]]:
    """(the valid cases, the removed ones with their reason); a kept case without an answer leaves Task 2."""
    kept, removed = split_valid(cases)
    for case in kept:
        if not case.answer.strip():
            ctx.exclude(case, "no_answer")
    return kept, removed
