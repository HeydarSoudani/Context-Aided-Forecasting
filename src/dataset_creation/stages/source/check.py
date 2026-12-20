"""Stage source, step 5, check: the validity checks, rule-based, no LLM.

Each check returns a removal reason or None. A case that fails one is valid for
neither task, so it is written to ``removed.jsonl`` and not to ``cases.jsonl``.

  - a question;
  - an answer that fits its type, when there is one: Yes / No for binary, one of the options for mcq and
    range (when options are given), a number for numeric, a JSON list for time_series;
  - a parseable resolution date T1;
  - the dataset's question date not after T1;
  - duplicate questions (same normalised text and answer) kept once.

A missing answer does not remove a case: a release may withhold the outcome of its
test cases while still giving their documents. Such a case is kept and taken out of
Task 2 (``task2_excluded = "source/no_answer"``), which needs y to compare with ŷ.

Not required: a question date (stage reference sets T0) or documents (they can come
from the merged corpus). A dataset adds its own checks with a ``CHECKS`` list in its
package (``datasets/<name>/__init__.py``).
"""

import json
import re
from datetime import date
from typing import Callable

from dataset_creation import registry
from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case

Check = Callable[[Case, dict], str | None]


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def has_question(case: Case, cfg: dict) -> str | None:
    return None if case.question.strip() else "no_question"


def answer_fits_type(case: Case, cfg: dict) -> str | None:
    t, a = case.answer_type, case.answer.strip()
    if not a:  # withheld: the case is kept, see the module docstring
        return None
    if t == "binary" and a.lower() not in ("yes", "no"):
        return "binary_answer_not_yes_no"
    if t in ("mcq", "range") and case.options and a not in case.options:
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


def has_resolution_date(case: Case, cfg: dict) -> str | None:
    return None if parse_date(case.t1) else "no_resolution_date"


def start_not_after_resolution(case: Case, cfg: dict) -> str | None:
    start, t1 = parse_date(case.question_start), parse_date(case.t1)
    if start and t1 and start > t1:
        return "question_start_after_t1"
    return None


CHECKS: list[Check] = [has_question, answer_fits_type, has_resolution_date, start_not_after_resolution]


def _key(case: Case) -> tuple[str, str]:
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    return norm(case.question), norm(case.answer)


def split_valid(cases: list[Case], cfg: dict, extra: list[Check] | None = None) -> tuple[list[Case], list[tuple[Case, str]]]:
    """(the valid cases, the removed ones with their reason)."""
    checks = CHECKS + list(extra or [])
    kept, removed, seen = [], [], set()
    for case in cases:
        reason = next((r for chk in checks if (r := chk(case, cfg))), None)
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
    kept, removed = split_valid(cases, ctx.cfg, getattr(registry.dataset(ctx.dataset), "CHECKS", None))
    for case in kept:
        if not case.answer.strip():
            ctx.exclude(case, "no_answer")
    return kept, removed
