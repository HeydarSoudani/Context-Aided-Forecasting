"""Stage relevance, step judge: does a document from before T0 report a target? A passage judge
(pipeline/prompts.py), one call per target and document.

  0 unrelated   another subject
  1 related     the same subject, but not what the target says (another period, place or direction)
  2 partly      a part of it or a more general condition, or that it may happen
  3 reported    says itself that it happened, held, or had been decided

Only a 3 whose quote is in the text makes a gold document. The judge is blind: it sees the target, T0 and the
document, never the question, y, y_hat or, of a development, its cause. Two causes can have a development in the
same words: it is judged once. A case without a gold document stays, with a label (``Work.pre_t0``), unless
calls on it failed: then it leaves Task 2 as ``judge_failed``, until it is run again.
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.pipeline.prompts import quoted
from dataset_creation.pipeline.state import by_grade
from dataset_creation.stages.relevance.work import Pair, State

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "judge")
REPORTED = 3


class Answer(BaseModel):
    reason: str | None = None
    quote: str | None = None
    grade: Literal[0, 1, 2, 3]


def messages(t0: str, p: Pair) -> list[dict]:
    return PROMPT.messages(statement=p.target.text, t0=t0, title=p.title or "(no title)",
                           published=p.date or "before T0", passage=p.text)


def used(p: Pair) -> str:
    if p.answer is None:
        return "failed"
    if p.answer.grade < REPORTED:
        return ""
    return "gold" if quoted(p.answer.quote, f"{p.title}\n{p.text}") else "quote_missing"


def run(state: State) -> None:
    state.calls = LLMCalls(state.ctx, state.ctx.cfg["llm"])
    pairs = [p for w in state.works for p in w.pairs]
    same: dict[tuple, list[Pair]] = {}   # the pairs of one case with the same statement and document: one call
    for w in state.works:
        for p in w.pairs:
            same.setdefault((w.case.case_id, w.case.t0, p.target.text, p.doc_id), []).append(p)
    todo = [(t0, group) for (_, t0, _, _), group in same.items()]
    for (_, group), answer in zip(todo, state.calls.run("judge", todo, lambda x: messages(x[0], x[1][0]), Answer)):
        for p in group:
            p.answer = answer
            p.used = used(p)
    for w in state.works:
        if w.failed and w.pre_t0 != "gold":
            state.exclude(w.case, "judge_failed")
    state.steps["judge"] = {
        "pairs": len(pairs), "calls": len(todo),
        "grades": by_grade(p.answer for p in pairs),
        "used": dict(Counter(p.used or "below_3" for p in pairs).most_common()),
        "cases": dict(Counter(w.pre_t0 for w in state.works if w.case.task2_excluded is None).most_common())}
