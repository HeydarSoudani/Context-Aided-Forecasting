"""Stage causes, step develop: what pointed to a cause by T0, its developments V_k. One call per cause of step select.

The model sees one cause, with its quotes and whether it held by T0, the other causes of the case (not to be
repeated), and everything the passages say led to a cause (E1, E2, ...). It gives up to ``max_developments``
developments: one of E1, E2, ... (``stated``), or one it proposes (``hypothesised``).

Code copies a stated development from step extract, which has its quote; it may have led to several causes, and is
then one of each. A cause has no development twice, the limit holds, one that says what a cause of the case says is
left out (``repeats``: the share of words that makes two articles copies; a rewording gets through), and one whose text names a day after T0, or that the model itself dates later (``when``), is marked (``after_t0``,
dates.py): it stays, but is not looked for before T0.

A hypothesised development may be untrue, and no call checks it: it counts only once stage relevance finds a
document from before T0 that reports it. What can be looked for before T0 are the ``targets`` of a cause
(schema.py): the cause itself when it held before T0, and its developments.

No case leaves here: one with nothing to look for stays, and so does one on which a call failed (``failed`` of its
row; the next run asks again).
"""

from pathlib import Path

from pydantic import BaseModel

from dataset_creation.corpora.merged import COPY_SHARE, content_words
from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import Cause, Development
from dataset_creation.stages.causes.dates import after_t0, later
from dataset_creation.stages.causes.work import State, Statement, Work, as_id

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "development_proposal")
HELD = {"yes": "It already held by T0.", "no": "It came after T0.", "unclear": "It is not clear whether it held by T0."}


class Proposal(BaseModel):
    link: str = ""
    when: str | None = None
    id: str | None = None
    development: str | None = None


class Answer(BaseModel):
    developments: list[Proposal]


def earlier_of(w: Work) -> dict[str, Statement]:
    """E1, E2, ...: everything a passage says led to a cause, of whichever cause."""
    return {f"E{i}": s for i, s in enumerate((s.earlier for s in w.found if s.earlier), 1)}


def messages(w: Work, c: Cause, cfg: dict) -> list[dict]:
    quotes = {plain(e.quote): f'\n    Quote ({e.date or "undated"}): "{e.quote}"' for e in reversed(c.evidence)}
    return PROMPT.messages(
        question=w.miss.question, happened=w.miss.happened, known=w.known, expected=w.miss.expected, t0=w.case.t0,
        cause=c.text + "".join(reversed(quotes.values())),
        held=HELD["no" if c.after_t0 else c.held_before_t0],   # a day after T0 in its text settles it
        others="\n".join(f"- {o.text}" for o in w.case.causes if o is not c) or "(none)",
        earlier="\n".join(f"{i}: {s.shown()}" for i, s in earlier_of(w).items()) or "(none)",
        max_developments=cfg["max_developments"])


def repeats(text: str, w: Work) -> bool:
    """Does it say what a cause of the case says, or a statement the passages gave as one?"""
    words = content_words(text)
    return (any(plain(text) == plain(s.text) for s in w.found)
            or any(words & of and len(words & of) >= COPY_SHARE * min(len(words), len(of)) for of in (content_words(c.text) for c in w.case.causes)))


def settle(w: Work, c: Cause, a: Answer, cfg: dict) -> int:
    """The developments of the cause; returns how many were left out because they repeat a cause."""
    events = earlier_of(w)
    taken, repeated = set(), 0
    for p in a.developments:
        event = events.get(as_id(p.id))
        text = event.text if event else (p.development or "").strip()
        if len(c.developments) == int(cfg["max_developments"]):
            break
        if not text or plain(text) in taken:
            continue
        taken.add(plain(text))
        if repeats(text, w):
            repeated += 1
            if event and not event.became:
                event.became = "repeats_a_cause"
            continue
        name = f"{c.cause_id}.D{len(c.developments) + 1}"
        if event:
            event.became = f"{event.became}, {name}" if event.became.startswith("K") else name
        c.developments.append(Development(
            name, text, "stated" if event else "hypothesised", p.link.strip(), [event.evidence] if event else [],
            after_t0=after_t0(text, w.case.t0) or later(p.when, w.case.t0)))
    return repeated


def run(state: State) -> None:
    todo = [(w, c) for w in state.todo for c in w.case.causes] if int(state.cfg["max_developments"]) else []
    answers = state.develop_calls.run("develop", todo, lambda wc: messages(*wc, state.cfg), Answer)
    repeated = 0
    for (w, c), a in zip(todo, answers):
        if a is None:
            w.failed += 1
        else:
            repeated += settle(w, c, a, state.cfg)
    found = [d for _, c in todo for d in c.developments]
    state.steps["develop"] = {
        "causes": len(todo), "failed": sum(a is None for a in answers), "developments": len(found),
        "left_out_repeats_a_cause": repeated,
        "named_a_day_after_t0": sum(bool(d.after_t0) for d in found),
        "after_t0_without_development": sum(not c.developments for _, c in todo if c.after_t0 or c.held_before_t0 != "yes"),
        "cases_without_target": sum(not w.case.targets() for w in state.todo)}
