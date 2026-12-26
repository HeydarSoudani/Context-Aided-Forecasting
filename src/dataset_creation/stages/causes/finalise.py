"""Stage causes, step finalise: the causes K_c of a case and their developments. One call per case.

The model gets every cause step extract found (C1, C2, ...) and what the passages say led to them (E1, E2,
...), each with its quote. It puts together those that say the same and gives each group a verdict: does it
explain why y came true rather than y_hat (``explains``), or why does it not (``Verdict``)? Of a group that
explains it says whether it held by T0 (that day included), and gives up to ``max_developments`` developments: one of E1, E2,
... (``stated``), or one it proposes (``hypothesised``). The first ``max_causes`` groups that explain are the causes.

It words no cause: it names the statement that says it best (``best``), and code copies that one, since a
statement of step extract has a quote that says it. A statement that also tells the outcome ("the bank cut its rate
because hiring was weak"; ``tells_outcome``) is taken only when the group has no other. A stated development is copied the same way; it may have
led to several causes, and is then one of each. Code also sees to the rest: an id that does not exist is
ignored, a statement named twice counts once, one the answer leaves out is ``not_mentioned``, a cause has no
development twice, the limits hold (a cause over ``max_causes`` is ``over_limit``), and a cause or development whose
text names a day after T0, or a development the model itself dates later (``when``), is marked (``after_t0``, dates.py): it stays, but is not looked for before T0. The model answers
without thinking: with it, half of the first calls thought past 8,000 tokens and gave no answer.

A hypothesised development may be untrue, and no call checks it: it counts only once stage relevance finds a
document from before T0 that reports it. What can be looked for before T0 are the ``targets`` of a cause
(schema.py): the cause itself when it held before T0, and its developments.

A case with no cause left leaves Task 2 as ``no_valid_cause``; one with nothing to look for stays.
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import Cause, Development
from dataset_creation.stages.causes.dates import after_t0, later
from dataset_creation.stages.causes.work import State, Statement, Work

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "finalise")
EXPLAINS = "explains"
Verdict = Literal["explains", "restates_outcome", "measurement", "after_outcome", "not_against_expected"]


class Proposal(BaseModel):
    link: str = ""
    when: str | None = None
    id: str | None = None
    development: str | None = None


class Group(BaseModel):
    ids: list[str]
    tells_outcome: list[str] = []
    best: str | None = None
    reason: str | None = None
    verdict: Verdict
    held_before_t0: Literal["yes", "no", "unclear"]
    developments: list[Proposal] = []


class Answer(BaseModel):
    groups: list[Group]


def earlier_of(w: Work) -> list[tuple[str, Statement]]:
    """(the id of its cause, the statement) for everything a passage says led to a cause."""
    return [(f"C{i}", s.earlier) for i, s in enumerate(w.found, 1) if s.earlier]


def shown(s: Statement) -> str:
    return f'{s.text}\n    Quote ({s.evidence.date or "undated"}): "{s.evidence.quote}"'


def messages(w: Work, cfg: dict) -> list[dict]:
    return PROMPT.messages(
        question=w.miss.question, happened=w.miss.happened, known=w.known, expected=w.miss.expected, t0=w.case.t0,
        causes="\n".join(f"C{i}: {shown(s)}" for i, s in enumerate(w.found, 1)),
        earlier="\n".join(f"E{i} (before {c}): {shown(s)}" for i, (c, s) in enumerate(earlier_of(w), 1)) or "(none)",
        max_developments=cfg["max_developments"])


def as_id(name: str | None) -> str:
    """An id as it is shown to the model (C1, E1), however it wrote it."""
    return (name or "").strip().upper()


def sources(statements: list[Statement]) -> int:
    """The documents that state a cause, those with the same sentence counted once: a wire story is one
    source in however many papers. (A copy that rewords the sentence is not recognised.)"""
    return len(set({s.evidence.doc_id: plain(s.evidence.quote) for s in reversed(statements)}.values()))


def developments(cause_id: str, t0: str, given: list[Proposal], events: dict[str, Statement], found: list[Statement], most: int) -> list[Development]:
    """Those of one cause, each once. One with the id of no earlier event is a proposed one; a proposed one that
    only copies a cause of the passages is left out."""
    out: list[Development] = []
    copies, taken = {plain(s.text) for s in found}, set()
    for p in given:
        event = events.get(as_id(p.id))
        text = event.text if event else (p.development or "").strip()
        if len(out) == most:
            break
        if not text or plain(text) in taken or (not event and plain(text) in copies):
            continue
        taken.add(plain(text))
        name = f"{cause_id}.D{len(out) + 1}"
        if event:
            event.became = f"{event.became}, {name}" if event.became else name
        out.append(Development(name, text, "stated" if event else "hypothesised", p.link.strip(),
                               [event.evidence] if event else [], after_t0=after_t0(text, t0) or later(p.when, t0)))
    return out


def settle(w: Work, a: Answer, cfg: dict) -> None:
    left = {f"C{i}": s for i, s in enumerate(w.found, 1)}
    events = {f"E{i}": s for i, (_, s) in enumerate(earlier_of(w), 1)}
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
                after_t0=after_t0(members[0].text, w.case.t0), reason=(g.reason or "").strip(),
                developments=developments(became, w.case.t0, g.developments, events, w.found, int(cfg["max_developments"]))))
    for s in left.values():
        s.became = "not_mentioned"


def run(state: State) -> None:
    todo = state.todo
    answers = state.finalise_calls.run("finalise", todo, lambda w: messages(w, state.cfg), Answer)
    for w, a in zip(todo, answers):
        if a is None:
            w.failed += 1
        else:
            settle(w, a, state.cfg)
        if not w.case.causes:
            state.leave(w, "no_valid_cause")
    became = Counter("in a cause" if s.became.startswith("K") else s.became or "failed" for w in todo for s in w.found)
    state.steps["finalise"] = {"cases": len(todo), "statements": dict(became.most_common()),
                               "causes": sum(len(w.case.causes) for w in state.todo),
                               "named_a_day_after_t0": sum(bool(x.after_t0) for w in state.todo for c in w.case.causes
                                                           for x in ((c,) if c.held_before_t0 == "yes" else ()) + (*c.developments,)),
                               "cases_without_target": sum(not w.case.targets() for w in state.todo)}
