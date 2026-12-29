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
    found: Found | None = None       # step rules, then step judge: found, impossible or open
    part: str = "rules"              # which of the two said so
    asked: tuple[str, str] | None = None   # step judge: (the question, the answer form) its passages are read for
    judge: Found | None = None       # step judge: what it found for the case, also when the rules found it
    day: object = None               # step select: the ``select.Day`` of T0
    days: list = field(default_factory=list)   # and the timeline of the prevailing expectation
    unit: float = 1.0                # the unit a numeric y is in (1,000: "142" stands for 142,000)

    @property
    def answer_type(self) -> str:
        return self.framing[0]


@dataclass
class State(StageState):
    hooks: Hooks
    docs: dict[str, Doc]             # the dataset's documents
    articles: object = None          # step search: the articles found for the cases (shared.pool.store.Articles)
    todo: list[Work] = field(default_factory=list)      # step prepare
    judged: list[Work] = field(default_factory=list)    # step judge: the cases it read
    passages: list = field(default_factory=list)        # what it reads (judge.Passage), prepared also when it does not run
    calls: object = None             # its LLM calls (pipeline.llm_calls.LLMCalls); None when it did not run
    chosen: list[Work] = field(default_factory=list)    # step select: with a T0 and a y_hat
    kept: list[Case] = field(default_factory=list)      # step check, then confirm: those that pass
    kept_works: list[Work] = field(default_factory=list)   # the same, as their ``Work``
