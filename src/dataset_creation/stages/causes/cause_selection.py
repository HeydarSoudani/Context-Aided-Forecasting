"""Stage causes, step select: the causes found, put together, the causes K_c of a case. One call per case, more when it has many.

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

A case with more than ``BATCH`` statements has them put together in batches first (``merge``): the same prompt, of whose answer
only the groups count. The first statement of each group goes on, with the others (``Statement.same``), until at most ``BATCH`` are
left or a round puts nothing together. The last call sees those and decides; the labels are its own. It sees at most ``BATCH``: of more
those most documents state, after the annotated ones, since a longer call would fail every time; the others are ``over_limit``.

A case leaves Task 2 here only when the call on it failed (``judge_failed``: run again).
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import NO_LABEL, Cause, Evidence
from dataset_creation.stages.causes.dates import after_t0
from dataset_creation.stages.causes.work import State, Statement, Work, as_id

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "cause_selection")


BATCH = 40   # statements in one call


class Group(BaseModel):
    ids: list[str]
    reason: str | None = None
    explains_deviation: Literal["yes", "no"]


class Answer(BaseModel):
    groups: list[Group]


def candidates(w: Work) -> list[Statement]:
    return w.found if w.shown is None else w.shown


def messages(w: Work, statements: list[Statement] | None = None) -> list[dict]:
    return PROMPT.messages(
        question=w.miss.question, outcome=w.miss.happened, expected=w.miss.expected,
        causes="\n".join(f'C{i}: {s.text}\n    Quote: "{s.evidence.quote}"' for i, s in enumerate(candidates(w) if statements is None else statements, 1)))


def grouped(statements: list[Statement], a: Answer) -> tuple[list[tuple[list[Statement], Group]], list[Statement]]:
    """(the groups of the answer, each with its statements, the most specific first; the statements it leaves out)."""
    left = {f"C{i}": s for i, s in enumerate(statements, 1)}
    groups = []
    for g in a.groups:
        members = [left.pop(i) for i in dict.fromkeys(map(as_id, g.ids)) if i in left]
        if members:
            groups.append((members, g))
    return groups, list(left.values())


def is_annotated(w: Work, statements: list[Statement]) -> bool:
    return any(s.evidence.doc_id in w.annotated for s in statements)


def whole(s: Statement) -> list[Statement]:
    """A statement with those found the same in the rounds before."""
    return [s, *(x for m in s.same for x in whole(m))]


def merge(state: State) -> int:
    """The rounds before the last call, for the cases with many statements; returns the calls. A batch whose call fails goes on as it is."""
    n, todo = 0, [w for w in state.todo if len(w.found) > BATCH]
    while todo:
        batches = [(w, candidates(w)[i:i + BATCH]) for w in todo for i in range(0, len(candidates(w)), BATCH)]
        answers = state.select_calls.run("select", batches, lambda b: messages(*b), Answer, label="select: merge")
        n += len(batches)
        shown: dict[int, list[Statement]] = {id(w): [] for w in todo}
        for (w, batch), a in zip(batches, answers):
            groups, left = grouped(batch, a) if a is not None else ([], batch)
            for (first, *others), _ in groups:
                first.same += others
                shown[id(w)].append(first)
            shown[id(w)] += left
        again = [w for w in todo if BATCH < len(shown[id(w)]) < len(candidates(w))]
        for w in todo:
            w.shown = shown[id(w)]
        todo = again
    for w in state.todo:
        if len(candidates(w)) > BATCH:
            ranked = sorted(w.shown, key=lambda s: (not is_annotated(w, whole(s)), -sources([x.evidence for x in whole(s)])))
            w.shown = ranked[:BATCH]
            for s in (x for s in ranked[BATCH:] for x in whole(s)):
                s.became = "over_limit"
    return n


def sources(evidence: list[Evidence]) -> int:
    """The documents that state a cause, those with the same sentence counted once: a wire story is one
    source in however many papers. (A copy that rewords the sentence is not recognised.)"""
    return len(set({e.doc_id: plain(e.quote) for e in reversed(evidence)}.values()))


def settle(w: Work, a: Answer, cfg: dict) -> None:
    found, left = grouped(candidates(w), a)
    # (its statements, the most specific first; yes | no | ""; the reason); stable: else as the model ranks them
    groups = [([x for s in members for x in whole(s)], g.explains_deviation, (g.reason or "").strip())
              for members, g in sorted(found, key=lambda x: x[1].explains_deviation != "yes")]
    groups += [(whole(s), "", "") for s in left]   # those the answer leaves out
    limit, annotated = int(cfg["max_causes"]), [is_annotated(w, members) for members, *_ in groups]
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
                became, members[0].text, [s.evidence for s in members], explains,
                after_t0=after_t0(members[0].text, w.case.t0), reason=reason, annotated=noted))


def run(state: State) -> None:
    todo, merging = state.todo, merge(state)
    answers = state.select_calls.run("select", todo, messages, Answer)
    for w, a in zip(todo, answers):
        if a is None:
            w.failed += 1
            state.leave(w, "judge_failed")
        else:
            settle(w, a, state.cfg)
    became = Counter("in a cause" if s.became.startswith("K") else s.became or "failed" for w in todo for s in w.found)
    causes = [c for w in state.todo for c in w.case.causes]
    state.steps["select"] = {"cases": len(todo), **({"calls_to_merge": merging} if merging else {}), "statements": dict(became.most_common()), "causes": len(causes),
                             "explains_deviation": dict(Counter(c.explains_deviation or NO_LABEL for c in causes).most_common()),
                             "named_a_day_after_t0": sum(bool(c.after_t0) for c in causes)}
    if any(w.annotated for w in todo):
        state.steps["select"] |= {"annotated": sum(c.annotated for c in causes), "moved_out": sum(w.moved_out for w in todo)}
