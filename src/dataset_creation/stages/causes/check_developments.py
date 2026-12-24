"""Stage causes, step check_developments: can a development be a retrieval target? A statement step, one
call per development, the same for stated and hypothesised ones. It is rejected when
  no_link            it made neither the cause nor its effect on the outcome more likely
  not_before_t0      it could not have been seen before T0: it came later, or nobody could report it
  restates_cause     it only says the cause in other words, and is a hypothesised one, or the cause did not
                     hold before T0 (step check_causes): then neither did this
  too_general        it would fit any case in any year
  reveals_outcome    it tells the outcome of the question: whoever judges documents against it must not know y
  check_failed       the call failed
Then the case's causes are final (``Case.causes``), with their ids. A valid cause may have no development; a
case none of whose causes has one leaves Task 2 as ``no_development``.
"""

from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.schema import Cause, Development
from dataset_creation.stages.causes.check_causes import quotes
from dataset_creation.stages.causes.work import State, Statement, Work

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "check_development")


class Answer(BaseModel):
    reason: str | None = None
    leads_to_cause: bool
    before_t0: bool
    restates_cause: bool
    specific: bool
    reveals_outcome: bool


def verdict(d: Statement, a: Answer | None, cause_held: bool) -> str:
    if a is None:
        return "check_failed"
    if not a.before_t0:
        return "not_before_t0"
    if a.reveals_outcome:
        return "reveals_outcome"
    if a.restates_cause and (d.origin == "hypothesised" or not cause_held):
        return "restates_cause"
    # the cause itself, when it held before T0, is stated too: it does not have to lead to itself
    if not a.leads_to_cause and not a.restates_cause:
        return "no_link"
    return "" if a.specific else "too_general"


def final(w: Work) -> list[Cause]:
    out = []
    for n, c in enumerate(w.causes, 1):
        kept = [d for d in c.developments if not d.rejected]
        out.append(Cause(f"K{n}", c.text, c.evidence, c.sources, c.check.held_before,
                         [Development(f"K{n}.D{i}", d.text, d.origin, d.link, d.evidence) for i, d in enumerate(kept, 1)]))
    return out


def run(state: State) -> None:
    items = [(w, c, d) for w in state.todo for c in w.causes for d in c.developments]
    answers = state.weigh("check_development", items, lambda x: PROMPT.messages(
        question=x[0].miss.question, happened=x[0].miss.happened, t0=x[0].case.t0, cause=x[1].text,
        development=x[2].text, quotes=quotes(x[2])), Answer)
    for (w, c, d), a in zip(items, answers):
        d.check, d.rejected = a, verdict(d, a, c.check.held_before == "yes")
        w.failed += a is None
    for w in state.todo:
        w.case.causes = final(w)
        if not any(c.developments for c in w.case.causes):
            state.exclude(w, "no_development")
    state.steps["check_developments"] = {
        origin: {"checked": len(of), "valid": sum(not d.rejected for d in of),
                 "rejected": dict(Counter(d.rejected for d in of if d.rejected).most_common())}
        for origin in ("stated", "hypothesised") for of in [[d for _, _, d in items if d.origin == origin]]}
