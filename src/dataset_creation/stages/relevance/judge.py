"""Stage relevance, step judge: does a document from before T0 report a target? A passage judge
(pipeline/prompts.py), one call per target and document, with the scale of UMBRELA (arXiv 2406.06519) worded for
a statement.

  0 unrelated   nothing to do with the target
  1 related     related to it, but does not report it
  2 partly      reports a part of it, something more general, or that it may happen
  3 reported    reports it, even if only in one sentence

Only a 3 whose quote is in the text makes a gold document. The calls are many, so the answer is short: the grade, and
the quote only with a 3; no reason. The judge sees the question (what the target refers
to), the target and the document. It does not see y, y_hat, whether the target is a cause or a development, or, of
a development, its cause; nor any date: code chose the documents by theirs (pool.py). Two causes can have a
development in the same words: it is judged once. A case without a gold document stays, with a label
(``Work.pre_t0``), unless calls on it failed: then it leaves Task 2 as ``judge_failed``, until it is run again.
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
    grade: Literal[0, 1, 2, 3]
    quote: str | None = None       # only with a 3


def messages(question: str, p: Pair) -> list[dict]:
    return PROMPT.messages(question=question, statement=p.target.text, title=p.title or "(no title)", passage=p.text)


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
            same.setdefault((w.case.case_id, w.case.question, p.target.text, p.doc_id), []).append(p)
    todo = [(question, group) for (_, question, _, _), group in same.items()]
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
