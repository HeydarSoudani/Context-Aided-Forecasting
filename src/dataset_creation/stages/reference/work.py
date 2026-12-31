"""Stage reference: what the steps hand to each other. A ``Work`` is one case on its way through them,
a ``State`` the run of one dataset."""

from dataclasses import dataclass, field

from dataset_creation.pipeline.state import StageState
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.reference.contract import Found, Hooks


@dataclass
class Work:
    """One case that has an outcome y_hat can be compared with."""

    case: Case
    framing: tuple[str, list[str]]   # the (answer_type, options) y and y_hat are compared in
    y: str                           # y in that form
    known: str                       # the day the outcome became known
    rules: Found | None = None       # step rules: what the dataset's rules said (kept when the judge takes the case over)
    found: Found | None = None       # step rules, then the LLM steps: found, impossible or open
    part: str = "rules"              # which of them said so: rules or judge
    asked: tuple[str, str] | None = None   # step rules, of a case that needs an LLM: (the question, the answer form)
    saved: dict | None = None        # ... its row of an earlier run, when what an LLM found then is kept as it is
    earlier: dict | None = None      # ... that row, whether or not it is kept: ``saved`` when its news is not here now
    held: bool = False               # ... it is over --limit: no LLM is asked about it in this run
    llm: str | None = None           # the model that worked on it in this run
    documents: dict | None = None    # step passages: the days and the number of the documents the judge reads
    file: dict | None = None         # step select: the case's file of that run (``saved``): its timeline, passages and the judge's findings
    judge: Found | None = None       # step judge: what it found for the case, also when the rules found it
    day: object = None               # step select: the ``select.Day`` of T0
    days: list = field(default_factory=list)   # and the timeline of the prevailing expectation
    measure: dict = field(default_factory=dict)   # ... Dr-CiK, when the judge ran: its ``votes`` and ``vs_rules`` (select.py)
    unit: float = 1.0                # the unit a numeric y is in (1,000: "142" stands for 142,000)

    @property
    def waiting(self) -> bool:
        """It needs an LLM, and none has worked on it."""
        return self.asked is not None and self.llm is None and self.saved is None

    @property
    def answer_type(self) -> str:
        return self.framing[0]


@dataclass
class State(StageState):
    hooks: Hooks
    docs: dict[str, Doc]             # the dataset's documents
    todo: list[Work] = field(default_factory=list)      # step prepare
    asked: list = field(default_factory=list)           # step passages: (the case, its passages) of those an LLM is asked about; none in a run without one
    passages: list = field(default_factory=list)        # ... all of them (judge.Passage)
    calls: object = None             # the LLM calls (pipeline.llm_calls.LLMCalls); None in a run without an LLM
    judged: list[Work] = field(default_factory=list)    # step judge: the cases it read
    chosen: list[Work] = field(default_factory=list)    # step select: with a T0 and a y_hat
    kept: list[Case] = field(default_factory=list)      # step check, then confirm: those that pass
    kept_works: list[Work] = field(default_factory=list)   # the same, as their ``Work``
