"""Stage causes, step select: the causes found, put together, the causes K_c of a case. One call per case.

The model gets every cause step extract found (C1, C2, ...), each with its quote. It puts together those that say
the same and says of each group whether it explains the deviation: why y came true and not y_hat
(``explains_deviation``; only here is a cause compared with y_hat). A "no" (it speaks for y_hat, or is the outcome
again or a part of it) takes nothing out: the cause stays with that label, since a wrong "no" could not be made
good later. The first ``max_causes`` groups are the causes, those that explain the deviation before the others;
step develop finds what pointed to each (development_proposal.py). When a cause happened is not asked: every cause
is looked for before T0, and the documents show whether it was there (stage relevance).

It words no cause: it names the most specific statement first (``ids``), and code copies that one, since a statement of
step extract has a quote that says it. Code also sees to the rest: an id that does not exist is ignored, and a
statement named twice counts once. Of a statement that is part of no cause it says why: the answer leaves it out
(``not_mentioned``), or its group is over ``max_causes`` (``over_limit``).
A cause whose text names a day after T0 is marked (``after_t0``, dates.py): it stays, but is not looked for before T0.

A case with no cause left (the answer names none of its statements) leaves Task 2 as ``no_valid_cause``.
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import Cause
from dataset_creation.stages.causes.dates import after_t0
from dataset_creation.stages.causes.work import State, Statement, Work, as_id

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "cause_selection")


class Group(BaseModel):
    ids: list[str]
    reason: str | None = None
    explains_deviation: Literal["yes", "no"]


class Answer(BaseModel):
    groups: list[Group]


def messages(w: Work) -> list[dict]:
    return PROMPT.messages(
        question=w.miss.question, outcome=w.miss.happened, expected=w.miss.expected,
        causes="\n".join(f'C{i}: {s.text}\n    Quote: "{s.evidence.quote}"' for i, s in enumerate(w.found, 1)))


def sources(statements: list[Statement]) -> int:
    """The documents that state a cause, those with the same sentence counted once: a wire story is one
    source in however many papers. (A copy that rewords the sentence is not recognised.)"""
    return len(set({s.evidence.doc_id: plain(s.evidence.quote) for s in reversed(statements)}.values()))


def settle(w: Work, a: Answer, cfg: dict) -> None:
    left = {f"C{i}": s for i, s in enumerate(w.found, 1)}
    for g in sorted(a.groups, key=lambda g: g.explains_deviation != "yes"):   # stable: else as the model ranks them
        members = [left.pop(i) for i in dict.fromkeys(map(as_id, g.ids)) if i in left]   # the most specific first
        if not members:
            continue
        became = f"K{len(w.case.causes) + 1}" if len(w.case.causes) < int(cfg["max_causes"]) else "over_limit"
        for s in members:
            s.became = became
        if became.startswith("K"):
            w.case.causes.append(Cause(
                became, members[0].text, [s.evidence for s in members], sources(members), g.explains_deviation,
                after_t0=after_t0(members[0].text, w.case.t0), reason=(g.reason or "").strip()))
    for s in left.values():
        s.became = "not_mentioned"


def run(state: State) -> None:
    todo = state.todo
    answers = state.select_calls.run("select", todo, messages, Answer)
    for w, a in zip(todo, answers):
        if a is None:
            w.failed += 1
        else:
            settle(w, a, state.cfg)
        if not w.case.causes:
            state.leave(w, "no_valid_cause")
    became = Counter("in a cause" if s.became.startswith("K") else s.became or "failed" for w in todo for s in w.found)
    causes = [c for w in state.todo for c in w.case.causes]
    state.steps["select"] = {"cases": len(todo), "statements": dict(became.most_common()), "causes": len(causes),
                             "explains_deviation": dict(Counter(c.explains_deviation for c in causes).most_common()),
                             "named_a_day_after_t0": sum(bool(c.after_t0) for c in causes)}
