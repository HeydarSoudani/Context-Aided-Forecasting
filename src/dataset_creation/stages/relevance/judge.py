"""Stage relevance, step judge: does a document from before T0 report a target? A passage judge
(pipeline/prompts.py), one call per target and document, with the scale of UMBRELA (arXiv 2406.06519) worded for
a statement.

  0 unrelated   nothing to do with the target
  1 related     related to it, but does not report it
  2 partly      reports a part of it, something more general, or that it may happen
  3 reported    reports it, even if only in one sentence

A long document is judged in parts, and has the best of their answers (``of_documents``).
Only a 3 whose quote is in the text makes a gold document. The calls are many, so the answer is short: the grade, and
the quote only with a 3; no reason. The judge sees the question (what the target refers
to), the target and the document. It does not see y, y_hat, whether the target is a cause or a development, or, of
a development, its cause; nor any date: code chose the documents (prepare.py). Two causes can have a
development in the same words: it is judged once. A case without a gold document stays, with a label
(``Work.pre_t0``). One whose calls failed for more than a few of its pairs (pipeline/state.py ``too_many_failed``) waits as
``judge_failed``, with gold documents or without, until it is run again.
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.pipeline.state import by_grade, too_many_failed
from dataset_creation.shared.passages import best_of_each
from dataset_creation.stages.relevance.work import Pair, State

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "judge")
REPORTED = 3


class Answer(BaseModel):
    grade: Literal[0, 1, 2, 3]
    quote: str | None = None       # only with a 3


def messages(question: str, p: Pair) -> list[dict]:
    return PROMPT.messages(question=question, statement=p.target.text, title=p.shown_title, passage=p.text)


def used(p: Pair) -> str:
    if p.answer is None:
        return "failed"
    if p.answer.grade < REPORTED:
        return ""
    return "gold" if p.has(p.answer.quote) else "quote_missing"


def of_documents(pairs: list[Pair]) -> list[Pair]:
    """One pair per target and document: of its parts the one that is gold, else one whose call failed (it may be), else the best grade."""
    return best_of_each(pairs, lambda p: (p.used == "gold", p.used == "failed", p.answer.grade if p.answer else 0),
                        lambda p: (p.target.target_id, p.doc_id))


def run(state: State) -> None:
    state.calls = LLMCalls(state.ctx, state.ctx.cfg["llm"])
    same: dict[tuple, list[Pair]] = {}   # the pairs of one case with the same statement and document: one call
    for w in state.works:
        for p in w.pairs:
            same.setdefault((w.case.case_id, w.case.question, p.target.text, p.place), []).append(p)
    todo = [(question, group) for (_, question, *_), group in same.items()]
    for (_, group), answer in zip(todo, state.calls.run("judge", todo, lambda x: messages(x[0], x[1][0]), Answer)):
        for p in group:
            p.answer = answer
            p.used = used(p)
    for w in state.works:
        w.pairs = of_documents(w.pairs)
        if too_many_failed(w.failed, len(w.pairs)):
            state.exclude(w.case, "judge_failed")
    pairs = [p for w in state.works for p in w.pairs]
    state.steps["judge"] = {
        "pairs": len(pairs), "calls": len(todo),
        "grades": by_grade(p.answer for p in pairs),
        "used": dict(Counter(p.used or "below_3" for p in pairs).most_common()),
        "cases": dict(Counter(w.pre_t0 for w in state.works if w.case.kept).most_common())}
