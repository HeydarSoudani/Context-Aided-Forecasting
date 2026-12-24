"""Stage causes, step develop: the developments of each valid cause.

  stated        the cause itself, when step check_causes says it held before T0, and what the passages say
                led to it (``earlier`` of step explain); those that say the same are put together
                (merge.py), and keep their quotes
  hypothesised  a statement step, one call per cause: what else could have been seen before T0 that made
                the cause more likely? At most ``max_hypothesised``, each with its link to the cause. The model
                is given the stated ones, to propose others, and not y or y_hat. It is asked for what
                to look for, not for what it remembers: many cases are newer than it, and it made up
                figures when asked for facts. So a hypothesised development may be untrue; it is
                labelled, and counts only once stage relevance finds a document from before T0
                that reports it
"""

from pathlib import Path

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.stages.causes.merge import merged
from dataset_creation.stages.causes.work import State, Statement

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "propose")


class Proposal(BaseModel):
    link: str
    development: str


class Answer(BaseModel):
    developments: list[Proposal]


def run(state: State) -> None:
    items = [(w, c) for w in state.todo for c in w.causes]
    stated = [([Statement(c.text, list(c.evidence))] if c.check.held_before == "yes" else []) + c.earlier for _, c in items]
    for (_, c), found in zip(items, merged(state, [(w, s) for (w, _), s in zip(items, stated)], "merge_developments")):
        c.developments = found
    most = int(state.cfg["max_hypothesised"])
    if most:
        answers = state.weigh("propose", items, lambda wc: PROMPT.messages(
            question=wc[0].miss.question, t0=wc[0].case.t0, cause=wc[1].text, most=most,
            stated="\n".join(f"- {d.text}" for d in wc[1].developments) or "(none)"), Answer)
        for (w, c), a in zip(items, answers):
            w.failed += a is None
            c.developments = c.developments + [Statement(p.development.strip(), origin="hypothesised", link=p.link.strip())
                                               for p in (a.developments if a else [])[:most] if p.development.strip()]
    state.steps["develop"] = {
        "causes": len(items),
        **{o: sum(d.origin == o for _, c in items for d in c.developments) for o in ("stated", "hypothesised")}}
