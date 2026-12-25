"""Stage causes, step explain: what the passages of a case give as the reason for the outcome.

A passage judge (pipeline/prompts.py), the counterpart of the judge of stage reference: one passage per call,
the same scale, and only a 3 counts. It sees y and y_hat: the question is why the one came true rather than
the other.

  0 unrelated     another subject, or the outcome is not reported (a preview, an earlier event)
  1 outcome only  reports the outcome and gives no reason
  2 hint          reports the outcome and something that may have played a part, without saying that it did
  3 explained     says itself what brought the outcome about

The answer has the sentence that reports the outcome (``outcome_quote``) and, of a 3, up to three causes:
what happened, the sentence that gives it as a reason (``quote``) and, when the passage says what led to it,
that too (``earlier``, with its own quote). Then, without an LLM (``settle``): a 1 to 3 whose outcome quote is
not in the passage does not report the outcome (``outcome_quote_missing``), a cause whose quote is not there is dropped, and
so is an ``earlier`` without its quote; a 3 left without a cause is ``quote_not_in_passage``.

A case with no passage that reports the outcome leaves Task 2 as ``no_outcome_passage``, one without a cause
as ``no_stated_cause``.
"""

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import quoted
from dataset_creation.schema import Evidence
from dataset_creation.stages.causes.work import State, Statement, Work

HERE = Path(__file__).parent / "prompts" / "explain"
PROMPTS = prompts.variants(HERE, fills={"rules": "dataset_rules", "examples": "examples"}, required=("examples",))
EXPLAINED = 3


class Reason(BaseModel):
    quote: str | None = None
    cause: str
    earlier_quote: str | None = None
    earlier: str | None = None


class Answer(BaseModel):
    reason: str | None = None
    outcome_quote: str | None = None
    grade: Literal[0, 1, 2, 3]
    causes: list[Reason] = []


@dataclass
class Passage:
    doc_id: str
    date: str | None
    source: str                    # own | corpus | annotation (the dataset's evidence statements)
    role: str
    title: str
    text: str
    answer: Answer | None = None
    used: str = ""                 # cause | hint | outcome | outcome_quote_missing | quote_not_in_passage | failed | ""

    def shown(self) -> dict:
        d = asdict(self)
        text = d.pop("text")
        return {**d, "answer": self.answer.model_dump() if self.answer else None, "text": text}


def settle(w: Work) -> None:
    for p in w.passages:
        a, text = p.answer, f"{p.title}\n{p.text}"
        if a is None:
            p.used = "failed"
            w.failed += 1
        elif a.grade == 0:
            p.used = ""
        elif not quoted(a.outcome_quote, text):
            p.used = "outcome_quote_missing"
        elif a.grade < EXPLAINED:
            p.used = "hint" if a.grade == 2 else "outcome"
        else:
            kept = [r for r in a.causes if r.cause.strip() and quoted(r.quote, text)]
            p.used = "cause" if kept else "quote_not_in_passage"
            for r in kept:
                cause = Statement(r.cause.strip(), [Evidence(p.doc_id, r.quote.strip(), p.date)])
                if (r.earlier or "").strip() and quoted(r.earlier_quote, text):
                    cause.earlier.append(Statement(r.earlier.strip(), [Evidence(p.doc_id, r.earlier_quote.strip(), p.date)]))
                w.found.append(cause)


def run(state: State) -> None:
    prompt = PROMPTS.get(state.ctx.dataset) or PROMPTS["default"]
    todo = [(w, p) for w in state.todo for p in w.passages]
    grades: Counter = Counter()

    def read(i: int, answer: Answer | None) -> str:
        todo[i][1].answer = answer
        grades[f"grade {answer.grade}" if answer else "failed"] += 1
        return ", ".join(f"{k} {v}" for k, v in sorted(grades.items(), reverse=True))

    state.calls.run("explain", todo, lambda wp: prompt.messages(
        question=wp[0].miss.question, happened=wp[0].miss.happened, expected=wp[0].miss.expected,
        title=wp[1].title or "(no title)", published=wp[1].date or "unknown", passage=wp[1].text), Answer, on_done=read)
    for w in state.todo:
        settle(w)
        if not w.found:
            reported = any(p.used in ("outcome", "hint", "quote_not_in_passage") for p in w.passages)
            state.exclude(w, "no_stated_cause" if reported else "no_outcome_passage")
    state.steps["explain"] = {
        "passages": len(todo),
        "grades": {str(g): sum(p.answer is not None and p.answer.grade == g for _, p in todo) for g in (3, 2, 1, 0)},
        "used": dict(Counter(p.used or "nothing" for _, p in todo).most_common()),
        "causes": sum(len(w.found) for w in state.works),
        "cases_with_cause": len(state.todo)}
