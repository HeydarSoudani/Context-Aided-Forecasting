"""Stage causes: what the steps hand to each other. A ``Work`` is one case on its way through them, a
``State`` the run of one dataset."""

from dataclasses import dataclass, field

from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.pipeline.state import StageState
from dataset_creation.schema import Case, Evidence
from dataset_creation.stages.causes.contract import Miss


@dataclass
class Statement:
    """What one passage gives as a cause, or as what led to one (step extract), with its quote."""

    text: str
    evidence: Evidence
    earlier: "Statement | None" = None   # of a cause: what the passage says led to it
    became: str = ""                     # the id of its cause (K1; step select) or its developments (K1.D1, K2.D1; step develop), else why it was dropped

    def shown(self) -> str:
        """As the prompts of steps select and develop show it."""
        return f'{self.text}\n    Quote ({self.evidence.date or "undated"}): "{self.evidence.quote}"'


def as_id(name: str | None) -> str:
    """An id as it is shown to the model (C1, E1), however it wrote it."""
    return (name or "").strip().upper()


@dataclass
class Work:
    case: Case
    miss: Miss
    known: str                         # the day the outcome became known
    passages: list = field(default_factory=list)            # cause_extraction.Passage
    found: list[Statement] = field(default_factory=list)    # step extract: a cause per quote
    failed: int = 0                    # LLM calls on the case that failed
    done: bool = False                 # it left Task 2: the next steps leave it alone


@dataclass
class State(StageState):
    extract_calls: LLMCalls
    select_calls: LLMCalls             # the same model, with the settings ``causes.select_llm``
    develop_calls: LLMCalls            # ... and ``causes.develop_llm``
    works: list[Work] = field(default_factory=list)

    @property
    def todo(self) -> list[Work]:
        return [w for w in self.works if not w.done]

    def leave(self, w: Work, reason: str) -> None:
        """The case leaves Task 2; for ``judge_failed`` when calls on it failed, as they may be why."""
        self.exclude(w.case, "judge_failed" if w.failed else reason)
        w.done = True
