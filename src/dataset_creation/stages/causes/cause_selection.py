"""Stage causes, step select: which of the causes found explain the miss, the causes K_c of a case. One call per case.

The model gets every cause step extract found (C1, C2, ...), each with its quote. It puts together those that say
the same and gives each group a verdict: does it explain why y came true rather than y_hat (``explains``), or why
does it not (``Verdict``)? Of each group it says whether it held by T0 (that day included). The first ``max_causes``
groups that explain are the causes; step develop finds what pointed to each (development_proposal.py).

It words no cause: it names the statement that says it best (``best``), and code copies that one, since a
statement of step extract has a quote that says it. A statement that also tells the outcome ("the bank cut its rate
because hiring was weak"; ``tells_outcome``) is taken only when the group has no other. Code also sees to the rest:
an id that does not exist is ignored, a statement named twice counts once, one the answer leaves out is
``not_mentioned``, a cause over ``max_causes`` is ``over_limit``, and a cause whose text names a day after T0 is
marked (``after_t0``, dates.py): it stays, but is not looked for before T0.

A case with no cause left leaves Task 2 as ``no_valid_cause``.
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
EXPLAINS = "explains"
Verdict = Literal["explains", "restates_outcome", "measurement", "after_outcome", "not_against_expected"]


class Group(BaseModel):
    ids: list[str]
    tells_outcome: list[str] = []
    best: str | None = None
    reason: str | None = None
    verdict: Verdict
    held_before_t0: Literal["yes", "no", "unclear"]


class Answer(BaseModel):
    groups: list[Group]


def messages(w: Work) -> list[dict]:
    return PROMPT.messages(
        question=w.miss.question, happened=w.miss.happened, known=w.known, expected=w.miss.expected, t0=w.case.t0,
        causes="\n".join(f"C{i}: {s.shown()}" for i, s in enumerate(w.found, 1)))


def sources(statements: list[Statement]) -> int:
    """The documents that state a cause, those with the same sentence counted once: a wire story is one
    source in however many papers. (A copy that rewords the sentence is not recognised.)"""
    return len(set({s.evidence.doc_id: plain(s.evidence.quote) for s in reversed(statements)}.values()))


def settle(w: Work, a: Answer, cfg: dict) -> None:
    left = {f"C{i}": s for i, s in enumerate(w.found, 1)}
    for g in a.groups:
        outcome = set(map(as_id, g.tells_outcome))   # the best first, those that also tell the outcome last
        ids = sorted((i for i in dict.fromkeys(map(as_id, g.ids)) if i in left), key=lambda i: (i in outcome, i != as_id(g.best)))
        members = [left.pop(i) for i in ids]
        if not members:
            continue
        became = g.verdict
        if g.verdict == EXPLAINS:
            became = f"K{len(w.case.causes) + 1}" if len(w.case.causes) < int(cfg["max_causes"]) else "over_limit"
        for s in members:
            s.became = became
        if became.startswith("K"):
            w.case.causes.append(Cause(
                became, members[0].text, [s.evidence for s in members], sources(members), g.held_before_t0,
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
                             "named_a_day_after_t0": sum(bool(c.after_t0) for c in causes if c.held_before_t0 == "yes")}
