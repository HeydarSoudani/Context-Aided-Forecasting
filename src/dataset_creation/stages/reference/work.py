"""Stage reference: what the steps hand to each other. A ``Work`` is one case on its way through them,
a ``State`` the run of one dataset."""

from collections import Counter
from dataclasses import dataclass, field

from dataset_creation.pipeline.context import StageContext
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
    asked: tuple[str, str] | None = None   # step judge: (the target, the answer form) its passages are read for
    judge: Found | None = None       # step judge: what it found for the case, also when the rules found it
    day: object = None               # step select: the ``select.Day`` of T0
    days: list = field(default_factory=list)   # and the timeline of the prevailing expectation
    unit: float = 1.0                # the unit a numeric y is in (1,000: "142" stands for 142,000)

    @property
    def answer_type(self) -> str:
        return self.framing[0]


@dataclass
class State:
    ctx: StageContext
    cfg: dict                        # the ``reference`` options of the config
    hooks: Hooks
    cases: list[Case]                # every case read; all are written
    eligible: list[Case]             # those still on the way to Task 2
    docs: dict[str, Doc]             # the dataset's documents
    selected: dict[str, dict]        # case_id -> the articles stage corpus selected for it
    dates: dict[str, list[str]]      # case_id -> the sorted dates of its documents
    todo: list[Work] = field(default_factory=list)      # step prepare
    by_rules: dict | None = None     # step rules: its tally
    by_judge: dict | None = None     # step judge: its tally of the open cases; None when it did not run
    judged: list[Work] = field(default_factory=list)    # the cases the judge was asked about
    passages: list = field(default_factory=list)        # what it reads (judge.Passage), prepared also when it does not run
    judge_report: dict | None = None  # how many cases and passages, the labels
    candidates: dict | None = None    # the documents behind the passages: how many, and why the others are not read
    calls: object = None             # its LLM calls (pipeline.llm_calls.LLMCalls)
    chosen: list[Work] = field(default_factory=list)    # step select: with a T0 and a y_hat
    kept: list[Case] = field(default_factory=list)      # step check: those that pass
    reasons: Counter = field(default_factory=Counter)   # reason -> cases excluded so far

    def exclude(self, case: Case, reason: str) -> None:
        self.ctx.exclude(case, reason)
        self.reasons[reason] += 1
