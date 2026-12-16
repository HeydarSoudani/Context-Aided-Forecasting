"""Stage prepare: rule-based filters, no LLM.

Shared checks (``CHECKS``), each returning a drop reason or None:
  - a question and an answer;
  - a parseable resolution date T1;
  - the source's question date not after T1;
  - duplicate questions (same normalised text and answer) kept once.

A dataset's own ``prepare.py`` can run these with more checks:
``run(ctx, extra_checks=[...])``.
"""

import re
from collections import Counter
from datetime import date
from typing import Callable

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.schema import Case

Check = Callable[[Case, dict], str | None]


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def has_question_and_answer(case: Case, cfg: dict) -> str | None:
    if not case.question.strip():
        return "no_question"
    if not case.answer.strip():
        return "no_answer"
    return None


def has_resolution_date(case: Case, cfg: dict) -> str | None:
    return None if parse_date(case.t1) else "no_resolution_date"


def start_not_after_resolution(case: Case, cfg: dict) -> str | None:
    start, t1 = parse_date(case.question_start), parse_date(case.t1)
    if start and t1 and start > t1:
        return "question_start_after_t1"
    return None


CHECKS: list[Check] = [has_question_and_answer, has_resolution_date, start_not_after_resolution]


def _key(case: Case) -> tuple[str, str]:
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    return norm(case.question), norm(case.answer)


def run(ctx, extra_checks: list[Check] | None = None) -> StageResult:
    cases = ctx.read_input()
    checks = CHECKS + list(extra_checks or [])
    kept, dropped, seen = [], Counter(), set()
    for case in cases:
        reason = next((r for chk in checks if (r := chk(case, ctx.cfg))), None)
        if reason is None and _key(case) in seen:
            reason = "duplicate"
        if reason:
            dropped[reason] += 1
            continue
        seen.add(_key(case))
        kept.append(case)
    ctx.write_output(kept)
    return StageResult(n_in=len(cases), n_out=len(kept), dropped=dropped)
