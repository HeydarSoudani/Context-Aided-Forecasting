"""Stage causes, step extract: the causes the passages of a case give for the outcome. One passage per call.

A passage judge (pipeline/prompts.py), the counterpart of the judge of stage reference: the same scale, and
only a 3 gives causes. It sees the question, y and the passage, and is asked why y came about. It does not see
y_hat: few articles say why one answer came true rather than another, and whether a cause speaks against y_hat
is for step select. Nor does it see the date of the passage: code chose the passages by it (prepare.py), and
step select has it beside each quote.

  0 unrelated     not about the outcome
  1 outcome only  about the outcome, without a cause
  2 hint          gives a possible cause and does not link it to the outcome
  3 explained     says what causes or caused the outcome

The grades are about the cause, not about whether the outcome is reported as past: the passages of Dr-CiK look
ahead to it, and those of the other datasets are from the day it was known on (prepare.py).

The grade is there to find the causes: without it the same model found 44 statements in place of 63 on the
dev sample. The answer of a 3 has up to ``max_causes`` causes: the sentence that gives it as a reason (``quote``) and what
happened (``cause``). Then, without an LLM (``settle``): a cause whose quote is not in the passage is dropped
(``quote_missing``; the passage is ``cause_quote_missing`` when none is left), of the others the first
``max_causes`` are kept (the rest: ``over_limit``), and a 3 that names no cause is ``cause_missing``.

A case with no passage about the outcome leaves Task 2 as ``no_outcome_passage``, one without a cause
as ``no_stated_cause``; either as ``judge_failed`` when the calls on more than a few of its passages failed
(pipeline/state.py ``too_many_failed``), as they may be why.
"""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.state import by_grade, too_many_failed
from dataset_creation.schema import Evidence
from dataset_creation.stages.causes.work import State, Statement, Work

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "cause_extraction")
HINT, EXPLAINED = 2, 3


class Reason(BaseModel):
    quote: str | None = None
    cause: str


class Answer(BaseModel):
    reason: str | None = None
    grade: Literal[0, 1, 2, 3]
    causes: list[Reason] = []


def settle(w: Work, limit: int) -> None:
    for p in w.passages:
        a = p.answer
        if a is None:
            p.used = "failed"
            w.failed += 1
        elif a.grade == 0:
            p.used = ""
        elif a.grade < EXPLAINED:
            p.used = "hint" if a.grade == HINT else "outcome"
        else:
            p.given = [Statement(r.cause.strip(), Evidence(p.doc_id, (r.quote or "").strip(), p.date), became="" if p.has(r.quote) else "quote_missing")
                       for r in a.causes if r.cause.strip()]
            valid = [s for s in p.given if not s.became]
            for s in valid[limit:]:
                s.became = "over_limit"
            p.used = "cause" if valid else "cause_quote_missing" if p.given else "cause_missing"
            w.found += valid[:limit]


def run(state: State) -> None:
    limit = int(state.cfg["max_causes"])
    prompt = replace(PROMPT, system=PROMPT.system.replace("{max_causes}", str(limit)))
    todo = [(w, p) for w in state.todo for p in w.passages]
    answers = state.extract_calls.run("extract", todo, lambda wp: prompt.messages(
        question=wp[0].miss.question, outcome=wp[0].miss.happened,
        title=wp[1].shown_title, passage=wp[1].text), Answer)
    for (_, p), answer in zip(todo, answers):
        p.answer = answer
    for w in state.todo:
        settle(w, limit)
        if not w.found:
            reported = any(p.used in ("outcome", "hint", "cause_missing", "cause_quote_missing") for p in w.passages)
            state.leave(w, "judge_failed" if too_many_failed(w.failed, len(w.passages)) else "no_stated_cause" if reported else "no_outcome_passage")
    state.steps["extract"] = {
        "passages": len(todo),
        "grades": by_grade(p.answer for _, p in todo),
        "used": dict(Counter(p.used or "not_about_outcome" for _, p in todo).most_common()),
        "causes": sum(len(w.found) for w in state.works),
        "left_out_quote_missing": sum(p.dropped("quote_missing") for _, p in todo),
        "left_out_over_limit": sum(p.dropped("over_limit") for _, p in todo),
        "cases_with_cause": len(state.todo)}
