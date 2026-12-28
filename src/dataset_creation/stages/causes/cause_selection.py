"""Stage causes, step select: the causes found, put together, the causes K_c of a case. One call per case.

The model gets every cause step extract found (C1, C2, ...), each with its quote. It puts together those that say
the same and says of each group whether it explains the deviation: why y came true and not y_hat
(``explains_deviation``; only here is a cause compared with y_hat). A "no" (it speaks for y_hat, or is the outcome
again or a part of it) takes nothing out: the cause stays with that label, since a wrong "no" could not be made
good later. Nor does an answer that leaves a statement out: it becomes a cause of its own, without a label, after the
others. The first ``max_causes`` are the causes of the case, those that explain the deviation before the others;
step develop finds what pointed to each (development_proposal.py). When a cause happened is not asked: every cause
is looked for before T0, and the documents show whether it was there (stage relevance).

It words no cause: it names first the statement that is most specific and does not tell the outcome (``ids``), and code copies that one, since a statement of
step extract has a quote that says it. Code also sees to the rest: an id that does not exist is ignored, and a
statement named twice counts once. A statement whose cause is over ``max_causes`` is marked ``over_limit``.
A cause whose text names a day after T0 is marked (``after_t0``, dates.py): it stays, but is not looked for before T0.

A cause one of whose quotes is of the dataset's own statement of why (``Work.annotated``; Dr-CiK) is marked
``annotated`` and comes first among those with its label. That can move another over ``max_causes``: ``moved_out`` counts them.

A case leaves Task 2 here only when the call on it failed (``judge_failed``: run again).
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import NO_LABEL, Cause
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
    groups = []   # (its statements, the most specific first; yes | no | ""; the reason)
    for g in sorted(a.groups, key=lambda g: g.explains_deviation != "yes"):   # stable: else as the model ranks them
        members = [left.pop(i) for i in dict.fromkeys(map(as_id, g.ids)) if i in left]
        if members:
            groups.append((members, g.explains_deviation, (g.reason or "").strip()))
    groups += [([s], "", "") for s in left.values()]   # those the answer leaves out
    limit, annotated = int(cfg["max_causes"]), [any(s.evidence.doc_id in w.annotated for s in members) for members, *_ in groups]
    labels = [explains for _, explains, _ in groups]   # in the order yes, no, "": an annotated cause stays with its label
    order = sorted(range(len(groups)), key=lambda i: (labels.index(labels[i]), not annotated[i]))
    w.moved_out = sum(i < limit for i in order[limit:])
    groups, annotated = [groups[i] for i in order], [annotated[i] for i in order]
    for (members, explains, reason), noted in zip(groups, annotated):
        became = f"K{len(w.case.causes) + 1}" if len(w.case.causes) < limit else "over_limit"
        for s in members:
            s.became = became
        if became.startswith("K"):
            w.case.causes.append(Cause(
                became, members[0].text, [s.evidence for s in members], sources(members), explains,
                after_t0=after_t0(members[0].text, w.case.t0), reason=reason, annotated=noted))


def run(state: State) -> None:
    todo = state.todo
    answers = state.select_calls.run("select", todo, messages, Answer)
    for w, a in zip(todo, answers):
        if a is None:
            w.failed += 1
            state.leave(w, "judge_failed")
        else:
            settle(w, a, state.cfg)
    became = Counter("in a cause" if s.became.startswith("K") else s.became or "failed" for w in todo for s in w.found)
    causes = [c for w in state.todo for c in w.case.causes]
    state.steps["select"] = {"cases": len(todo), "statements": dict(became.most_common()), "causes": len(causes),
                             "explains_deviation": dict(Counter(c.explains_deviation or NO_LABEL for c in causes).most_common()),
                             "named_a_day_after_t0": sum(bool(c.after_t0) for c in causes)}
    if any(w.annotated for w in todo):
        state.steps["select"] |= {"annotated": sum(c.annotated for c in causes), "moved_out": sum(w.moved_out for w in todo)}
