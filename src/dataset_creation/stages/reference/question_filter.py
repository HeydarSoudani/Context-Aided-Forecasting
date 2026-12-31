"""Stage reference, step filter: could anybody have expected an answer to the question before the outcome?

"Who will win the race?" has favourites; "near which town will the trains collide?" is about an event nobody saw coming, and no
search finds what was expected. One short LLM call per question takes the second kind out before its passages are read:
``no_expectation_possible``. The model sees the question as the judge gets it, never y or a document, and says yes when in doubt: a
wrong yes costs some calls, a wrong no a case.

Only for a dataset that asks for it (``QUESTION_FILTER`` of contract.py: OpenForesight, WorldReasoner): every question of ReFoRM is about
a figure people forecast, and those of Dr-CiK are answered from its own documents. Only for the cases an LLM works on in this
run. A call that failed counts as yes. The answer and its reason are in the case's row (``info.filter``).
"""

from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.stages.reference.contract import impossible
from dataset_creation.stages.reference.work import State, Work

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "question_filter")


class Answer(BaseModel):
    reason: str | None = None   # first, so that the decision follows from it; only to read
    possible: Literal["yes", "no"]


def messages(w: Work) -> list[dict]:
    return PROMPT.messages(question=w.asked[0])


def run(state: State) -> None:
    counts = state.steps["filter"] = {"asked": "yes"}
    if not state.hooks.QUESTION_FILTER:
        counts["asked"] = "no: this dataset needs no filter"
        return
    if state.calls is None:
        counts["asked"] = "no: no LLM is asked in this run"
        return
    asked = [w for w, _ in state.asked if not w.held]
    answers = state.calls.run("filter", asked, messages, Answer)
    for w, answer in zip(asked, answers):
        if answer is None:
            continue
        w.filter = answer.model_dump()
        if answer.possible == "no":
            w.found, w.part, w.llm = impossible("no_expectation_possible"), "filter", state.calls.model
    counts.update(questions=len(asked), answers=dict(Counter(a.possible if a else "failed" for a in answers).most_common()))
