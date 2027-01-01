"""Stage causes: what the steps hand to each other. A ``Work`` is one case on its way through them, a
``State`` the run of one dataset."""

from dataclasses import dataclass, field

from dataset_creation.shared.leads import Lead
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.pipeline.state import StageState
from dataset_creation.schema import Case, Evidence
from dataset_creation.stages.causes.contract import Miss, Passage


@dataclass
class Statement:
    """What one passage gives as a cause (step extract), with its quote."""

    text: str
    evidence: Evidence
    same: list["Statement"] = field(default_factory=list)   # step select, of a case with many: those found the same before the last call
    became: str = ""                     # the id of its cause (K1; step select), else over_limit


def as_id(name: str | None) -> str:
    """An id as it is shown to the model (C1), however it wrote it."""
    return (name or "").strip().upper()


@dataclass
class Work:
    case: Case
    miss: Miss
    known: str                         # the day the outcome became known
    passages: list[Passage] = field(default_factory=list)
    found: list[Statement] = field(default_factory=list)    # step extract: a cause per quote
    shown: list[Statement] | None = None                    # step select: those the last call sees (None: all; the others are in their ``same``)
    failed: int = 0                    # LLM calls on the case that failed
    # from the dataset's own annotations (dataset_creation/shared/leads.py):
    annotated: set[str] = field(default_factory=set)        # the passages that are the dataset's own statement of why
    moved_out: int = 0                 # causes over ``max_causes`` only because annotated ones come first
    events: list[Lead] = field(default_factory=list)        # its events before T0, by date
    documents_before: int = 0          # of a case with events: the documents stage relevance will judge per target, at most
    linked: dict[str, str] = field(default_factory=dict)    # step link: event -> its development, or why it is none
    done: bool = False                 # it left Task 2: the next steps leave it alone


@dataclass
class State(StageState):
    extract_calls: LLMCalls
    select_calls: LLMCalls             # the same model, with the settings ``causes.select_llm``
    develop_calls: LLMCalls            # ... and ``causes.develop_llm``
    link_calls: LLMCalls               # ... and ``causes.link_llm``
    works: list[Work] = field(default_factory=list)

    @property
    def todo(self) -> list[Work]:
        return [w for w in self.works if not w.done]

    def leave(self, w: Work, reason: str) -> None:
        """The case leaves Task 2; for ``judge_failed`` when calls on it failed, as they may be why."""
        self.exclude(w.case, "judge_failed" if w.failed else reason)
        w.done = True
