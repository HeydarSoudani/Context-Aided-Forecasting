"""What a dataset gives stage reference: the module ``datasets/<name>/reference.py``, every part optional
(``Hooks`` holds the defaults).

The two parts that find what was expected:

    rules(case, cfg, docs) -> Found   from the dataset's gold fields, prices, annotations and the outside
                           records of dataset_creation/expectations, no LLM. ``docs``: doc_id -> Doc, the
                           dataset's documents. It may see y. Without it every case is open.
The judge (step 3, judge.py) is one task for every dataset; a dataset only says what it is asked about:

    judge_question(case) -> dict | None   the values of the question's wording in prompts/judge/<dataset>.txt
                           (``$name`` of its ``---question---``; with "kind": of ``---question_<kind>---``
                           and ``---answer_<kind>---``); None: the judge is not asked about the case.
                           ``case`` comes without y, the dataset's reasoning and the outcome documents;
                           nothing of ``meta`` that tells the outcome may go in. Default: the question
                           and how it is resolved.
    judge_reads(case, title, text) -> bool   is this document read for the case? (default: all of
                           candidates.py) The place to narrow the passages with the annotations. Asked
                           on the whole text, before the caps on the number of documents.
    judge_value(case, value) -> str | None   what the judge copied from a passage, in the form y_hat is
                           compared in (default: as it is); None: not usable

The rules return a ``Found``: found (dated expectations), impossible (a reason: the case leaves Task 2) or
open; the judge turns a case into found or leaves it open. Neither picks T0 or y_hat: step select does, the same way for every dataset (select.py).

What it can say about its cases (the default is below):

    USE_CORPUS             False: the dataset has no selected forecast-news articles
    JUDGE_MAJORITY         True: when the judge ran, y_hat must be what more than half of its statements say, also
                           a y_hat of the rules (default False: the rules keep theirs)
    framing(case)          (answer_type, options) in which y and y_hat are compared
    outcome(case, cfg)     y in that form (default: the answer as it is)
    unit(case)             the unit a numeric answer is in: 1,000 when "142" stands for 142,000 (default:
                           what the question says, ``values.declared_unit``; else 1)
    expectations_needed(case)   the outside records to fetch for it, beside its market match:
                           {"kalshi": (series, month) pairs, "steo": months} (default: none). Asked by
                           stage source, step expectations, which fetches them
    known(case)            the day the outcome became known (default T1): T0 is before it
    earliest_outcome(case) the first day the outcome can be reported: the question was opened, or the period
                           it is about ended (default None: not known). A fact dated before it is an
                           earlier event or an interim value, not the outcome (judge.settle)
    fixed_t0(case)         a T0 the dataset sets (default None: step select picks it)
    latest_date(case, cfg, known)   the last date of a document given to the judge (default: buffer_days
                           before ``known``)
    report(case, t0, days, cfg)     more to record about a chosen T0 (``days``: select.Day)
"""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from types import ModuleType

from dataset_creation import registry
from dataset_creation.schema import Case

FOUND, IMPOSSIBLE, OPEN = "found", "impossible", "open"


def shift(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


@dataclass
class Expectation:
    """What was expected on a day, by whom, and where it says so."""

    date: str
    value: str | None              # the expected answer; None: that day's source favours none (a tie)
    #                                (step select puts it in the form and unit of y)
    source: str                    # market | official (a published forecast) | own | corpus
    doc_id: str
    kind: str = "other"            # market, consensus, poll, odds, guidance, plan, forecast, ...
    holder: str = ""
    quote: str = ""
    probability: float | None = None     # the probability the source gives the value
    y_probability: float | None = None   # and the one it gives y, when it prices every answer
    wrong: bool | None = None      # set by the rules when comparing the value with y is not enough (a
    #                                range); None: step select compares them
    raw: str | None = None         # the value as it was stated, kept by step select when it changes ``value``


@dataclass
class Found:
    status: str                    # FOUND | IMPOSSIBLE | OPEN
    expectations: list[Expectation] = field(default_factory=list)
    daily: bool = False            # True: one expectation a day, already the prevailing one (a market's
    #                                favourite); False: statements of single sources
    reason: str | None = None      # why it is impossible
    info: dict = field(default_factory=dict)   # recorded with the case (reference.jsonl: info)

    def __post_init__(self):
        if self.status not in (FOUND, IMPOSSIBLE, OPEN):
            raise ValueError(f"status {self.status!r}")
        if self.status == FOUND and not self.expectations:
            raise ValueError("found without expectations")
        if self.status == IMPOSSIBLE and not self.reason:
            raise ValueError("impossible without a reason")


def found(expectations: list[Expectation], daily: bool = False, **info) -> Found:
    return Found(FOUND, expectations, daily, info=info)


def impossible(reason: str, **info) -> Found:
    return Found(IMPOSSIBLE, reason=reason, info=info)


def still_open(**info) -> Found:
    return Found(OPEN, info=info)


def default_question(case: Case) -> dict:
    """The default question of the judge: the question and how it is resolved (HTML tags removed)."""
    criteria = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", case.resolution_criteria or "")).strip()
    return {"question": case.question.strip(), "criteria": criteria or "(not given)"}


class Hooks:
    USE_CORPUS = True
    JUDGE_MAJORITY = False

    def __init__(self, module: ModuleType | None):
        for name in ("USE_CORPUS", "JUDGE_MAJORITY", "rules", "judge_question", "judge_reads", "judge_value", "framing", "outcome", "unit", "expectations_needed", "known", "earliest_outcome", "fixed_t0",
                     "latest_date", "report"):
            if hasattr(module, name):
                setattr(self, name, getattr(module, name))

    @classmethod
    def of(cls, dataset: str) -> "Hooks":
        return cls(registry.module(dataset, "reference"))

    @staticmethod
    def rules(case: Case, cfg: dict, docs: dict) -> Found:
        return still_open()

    @staticmethod
    def judge_question(case: Case) -> dict | None:
        return default_question(case)

    @staticmethod
    def judge_reads(case: Case, title: str, text: str) -> bool:
        return True

    @staticmethod
    def judge_value(case: Case, value: str) -> str | None:
        return value

    @staticmethod
    def framing(case: Case) -> tuple[str, list[str]]:
        return case.answer_type, list(case.options) or (["Yes", "No"] if case.answer_type == "binary" else [])

    @staticmethod
    def outcome(case: Case, cfg: dict) -> str | None:
        return case.answer

    @staticmethod
    def unit(case: Case) -> float:
        from dataset_creation.stages.reference import values   # values imports nothing of this module
        return values.declared_unit(case.question)

    @staticmethod
    def expectations_needed(case: Case) -> dict:
        return {}

    @staticmethod
    def known(case: Case) -> str | None:
        return case.t1

    @staticmethod
    def earliest_outcome(case: Case) -> str | None:
        return None

    @staticmethod
    def fixed_t0(case: Case) -> str | None:
        return None

    @staticmethod
    def latest_date(case: Case, cfg: dict, known: str) -> str | None:
        return shift(known, -int(cfg["buffer_days"]))

    @staticmethod
    def report(case: Case, t0: str, days: list, cfg: dict) -> dict:
        return {}
