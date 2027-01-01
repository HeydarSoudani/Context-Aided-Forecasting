"""Stage causes, step develop: what came before a cause and led to it or was an early sign of it, its developments V_k. One call per case.

The model sees the question, y and the causes of step select (C1, C2, ...) with
their quotes. It proposes up to ``max_developments`` developments per cause, each with a reason; all causes in one
call, so that no two of them get the same development.
It does not see y_hat: a development is about the cause, and which causes speak against y_hat is said by step select.
Nor does it see T0: a development is a statement without a date, and the documents show whether it was there by T0.

All are ``hypothesised``: the model proposes them, and no call checks them here. One counts only once stage relevance
finds a document from before T0 that reports it. What can be looked for before T0 are the ``targets`` of a cause
(schema.py): the cause itself and its developments.

Code sees to the rest: an id that does not exist is ignored, a case has no development twice, the limit holds, one in
nearly the words of a cause of the case is left out (``repeats``; a rewording gets through: an early sign, "the Fed had
signalled that it would raise rates", also has most words of its cause, and must not be lost), and one whose text
names a day after T0 is marked (``after_t0``, dates.py): it stays, but is not looked for before T0.

No case leaves here: one with nothing to look for stays, and so does one on which a call failed (``failed`` in
judge.jsonl; the next run asks again).
"""

from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel

from dataset_creation.shared.text import COPY_SHARE, content_words
from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import Cause, Development
from dataset_creation.stages.causes.dates import after_t0
from dataset_creation.stages.causes.work import State, Work, as_id

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "development_proposal")
MAX_QUOTES = 5   # shown of a cause: a large news event has a hundred that say the same, and the prompt would not fit the model


class Proposal(BaseModel):
    reason: str = ""
    development: str


class OfCause(BaseModel):
    id: str
    developments: list[Proposal] = []


class Answer(BaseModel):
    causes: list[OfCause]


def shown(c: Cause) -> str:
    """A cause with its first ``MAX_QUOTES`` quotes, the same sentence once (all are in causes.jsonl)."""
    quotes: dict[str, str] = {}
    for e in c.evidence:
        quotes.setdefault(plain(e.quote), e.quote)
    return c.text + "".join(f'\n    Quote: "{q}"' for q in list(quotes.values())[:MAX_QUOTES])


def messages(w: Work, cfg: dict) -> list[dict]:
    prompt = replace(PROMPT, system=PROMPT.system.replace("{max_developments}", str(int(cfg["max_developments"]))))
    return prompt.messages(
        question=w.miss.question, outcome=w.miss.happened,
        causes="\n".join(f"C{i}: {shown(c)}" for i, c in enumerate(w.case.causes, 1)))


def alike(a: str, b: str) -> bool:
    """Do two statements say the same in nearly the same words? Most words of the longer of the two have to be in the
    other: a development that holds a short cause whole and says more is another statement."""
    x, y = content_words(a), content_words(b)
    return plain(a) == plain(b) or (bool(x & y) and len(x & y) >= COPY_SHARE * max(len(x), len(y)))


def repeats(text: str, w: Work) -> bool:
    """Is it a cause of the case in nearly the same words, or a statement the passages gave as one?"""
    return any(plain(text) == plain(s.text) for s in w.found) or any(alike(text, c.text) for c in w.case.causes)


def settle(w: Work, a: Answer, cfg: dict) -> int:
    """The developments of the causes; returns how many were left out because they repeat a cause."""
    causes = {f"C{i}": c for i, c in enumerate(w.case.causes, 1)}
    taken, repeated = set(), 0
    for of in a.causes:
        c = causes.get(as_id(of.id))
        for p in of.developments if c else []:
            text = p.development.strip()
            if len(c.developments) == int(cfg["max_developments"]):
                break
            if not text or plain(text) in taken:
                continue
            taken.add(plain(text))
            if repeats(text, w):
                repeated += 1
                continue
            c.developments.append(Development(
                f"{c.cause_id}.D{len(c.developments) + 1}", text, "hypothesised", p.reason.strip(), after_t0=after_t0(text, w.case.t0)))
    return repeated


def run(state: State) -> None:
    todo = state.todo if int(state.cfg["max_developments"]) else []
    answers = state.develop_calls.run("develop", todo, lambda w: messages(w, state.cfg), Answer)
    repeated = 0
    for w, a in zip(todo, answers):
        if a is None:
            w.failed += 1
        else:
            repeated += settle(w, a, state.cfg)
    causes = [c for w in todo for c in w.case.causes]
    found = [d for c in causes for d in c.developments]
    state.steps["develop"] = {
        "cases": len(todo), "failed": sum(a is None for a in answers), "causes": len(causes), "developments": len(found),
        "left_out_repeats_a_cause": repeated,
        "named_a_day_after_t0": sum(bool(d.after_t0) for d in found),
        "causes_without_development": sum(not c.developments for c in causes),
        "cases_without_target": sum(not w.case.targets() for w in state.todo)}
