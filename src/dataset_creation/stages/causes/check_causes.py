"""Stage causes, step check_causes: is a cause one of this miss? A statement step, one call per cause, with
its quotes. A cause is rejected when
  not_against_expected   it does not make y more likely than y_hat: a reason why something else happened, or
                         one that speaks for y_hat as much
  restates_outcome       it is the outcome in other words, or a component of the figure asked about. Then its
                         other wordings (step merge) are tried, up to ``REWORDINGS``: one passage says the reason
                         and the outcome in one breath, another the reason alone
  after_outcome          it came after the outcome was known: a reason for something that followed
  measurement            it is an error or a change of measurement, not a development in the world
  check_failed           the call failed
``held_before_t0`` (yes, no, unclear) decides nothing here: a cause that held is a development of its own
(step develop). A case without a valid cause leaves Task 2 as ``no_valid_cause``.
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.stages.causes.work import State, Statement

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "check_cause")
MAX_QUOTES = 5
REWORDINGS = 3


class Answer(BaseModel):
    reason: str | None = None
    ids: list[str] = []
    favours: Literal["came_true", "expected", "neither"]
    restates_outcome: bool
    measurement: bool
    after_outcome: bool
    held_before: Literal["yes", "no", "unclear"]


def verdict(a: Answer | None) -> str:
    if a is None:
        return "check_failed"
    if a.measurement:
        return "measurement"
    if a.restates_outcome:
        return "restates_outcome"
    if a.after_outcome:
        return "after_outcome"
    return "" if a.favours == "came_true" else "not_against_expected"


def quotes(s: Statement) -> str:
    return "(none)" if not s.evidence else "\n".join(f'Q{i} ({e.date or "undated"}): "{e.quote}"' for i, e in enumerate(s.evidence[:MAX_QUOTES], 1))


def run(state: State) -> None:
    items = [(w, c) for w in state.todo for c in w.found]
    ask, reworded = items, 0
    for left in range(REWORDINGS, -1, -1):
        answers = state.weigh("check_cause", ask, lambda wc: PROMPT.messages(
            question=wc[0].miss.question, happened=wc[0].miss.happened, expected=wc[0].miss.expected,
            known=wc[0].known, t0=wc[0].case.t0, cause=wc[1].text, quotes=quotes(wc[1])), Answer)
        for (w, c), a in zip(ask, answers):
            c.check, c.rejected = a, verdict(a)
            w.failed += a is None
        ask = [(w, c) for w, c in ask if left and c.rejected == "restates_outcome" and c.wordings]
        for _, c in ask:
            c.text, first = c.wordings.pop(0)
            c.evidence.sort(key=lambda e: e != first)   # its quote first
            reworded += 1
    for w in state.todo:
        if not w.causes:
            state.exclude(w, "no_valid_cause")
    state.steps["check_causes"] = {
        "causes": len(items), "reworded": reworded, "valid": sum(not c.rejected for _, c in items),
        "rejected": dict(Counter(c.rejected for _, c in items if c.rejected).most_common()),
        "held_before_t0": dict(Counter(c.check.held_before for _, c in items if not c.rejected).most_common())}
