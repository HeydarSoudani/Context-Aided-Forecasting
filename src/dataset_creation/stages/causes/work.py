"""Stage causes: what the steps hand to each other. A ``Work`` is one case on its way through them, a
``State`` the run of one dataset."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import Case, Evidence
from dataset_creation.stages.causes.contract import Hooks, Miss


@dataclass
class Statement:
    """A cause or a development while the steps work on it."""

    text: str
    evidence: list[Evidence] = field(default_factory=list)
    origin: str = "stated"             # of a development
    link: str = ""                     # of a hypothesised development: how it led to the cause
    earlier: list["Statement"] = field(default_factory=list)        # of a cause: what the passages say led to it
    wordings: list[tuple[str, Evidence]] = field(default_factory=list)   # of a cause: how its other passages say it (step merge)
    developments: list["Statement"] = field(default_factory=list)   # of a cause: step develop
    check: Any = None                  # the answer of the step that checked it (None: its call failed)
    rejected: str = ""                 # why it did not pass that step ("": it did)

    @property
    def sources(self) -> int:
        """The documents that state it, those with the same sentence counted once: a wire story is one
        source in however many papers. (A copy that rewords the sentence is not recognised.)"""
        first = {e.doc_id: plain(e.quote) for e in reversed(self.evidence)}
        return len(set(first.values()))


@dataclass
class Work:
    case: Case
    miss: Miss
    known: str                         # the day the outcome became known
    passages: list = field(default_factory=list)            # explain.Passage
    found: list[Statement] = field(default_factory=list)    # step explain: a cause per quote; step merge: put together
    failed: int = 0                    # LLM calls on the case that failed
    done: bool = False                 # it left Task 2: the next steps leave it alone

    @property
    def causes(self) -> list[Statement]:
        """Those not rejected."""
        return [c for c in self.found if not c.rejected]


@dataclass
class State:
    ctx: StageContext
    cfg: dict                          # the ``causes`` options of the config
    hooks: Hooks
    cases: list[Case]                  # every case read
    eligible: list[Case]               # those still on the way to Task 2: each gets a row
    calls: LLMCalls                    # of steps explain and merge
    statement_calls: LLMCalls          # of the steps that check and propose: the same model, with the settings ``causes.statement_llm``
    works: list[Work] = field(default_factory=list)
    steps: dict[str, dict] = field(default_factory=dict)    # step -> its counts, printed after it and ``steps`` of funnel.json
    reasons: Counter = field(default_factory=Counter)       # reason -> cases excluded so far

    @property
    def todo(self) -> list[Work]:
        return [w for w in self.works if not w.done]

    def weigh(self, step: str, items: list, messages_of, schema) -> list:
        """The answers of a step that checks or proposes, by the model with thinking. A call that fails (it
        thought past its budget) is asked again without, and on a rerun that answer is found in the cache."""
        out = [None] * len(items)
        second = f"{step}_without_thinking"
        plain_ones = [i for i, x in enumerate(items) if self.calls.key(second, messages_of(x), schema) in self.calls.cache]
        think = [i for i in range(len(items)) if i not in set(plain_ones)]
        for i, a in zip(think, self.statement_calls.run(step, [items[i] for i in think], messages_of, schema)):
            out[i] = a
        again = plain_ones + [i for i in think if out[i] is None]
        for i, a in zip(again, self.calls.run(second, [items[i] for i in again], messages_of, schema)):
            out[i] = a
        return out

    def exclude(self, w: Work, reason: str) -> None:
        """The case leaves Task 2; for ``judge_failed`` when calls on it failed, as they may be why."""
        reason = "judge_failed" if w.failed else reason
        self.ctx.exclude(w.case, reason)
        self.reasons[reason] += 1
        w.done = True
