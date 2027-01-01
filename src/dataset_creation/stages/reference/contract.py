"""What a dataset gives stage reference: the module ``datasets/<name>/reference.py``, every part optional
(``Hooks`` holds the defaults).

The two parts that find what was expected:

    rules(case, cfg, docs) -> Found   from the dataset's gold fields, prices, annotations and the outside
                           records of dataset_creation/external/expectations, no LLM. ``docs``: doc_id -> Doc, the
                           dataset's documents. It may see y. Without it every case is open.
The judge (judge.py) is one task for every dataset; a dataset only says what it is asked about:

    judge_question(case) -> dict | None   the values of the question's wording in prompts/judge/<dataset>.txt
                           (``$name`` of its ``---question---``; with "kind": of ``---question_<kind>---``
                           and ``---answer_<kind>---``); None: the judge is not asked about the case.
                           ``case`` comes without y, the dataset's reasoning and the outcome documents;
                           nothing of ``meta`` that tells the outcome may go in. Default: the question
                           and how it is resolved.
    search_query(case, asked) -> str   what the articles are searched for (BM25), without the outcome. ``asked``: the question as the judge
                           reads it. Default: the case's own question
    judge_value(case, value) -> str | None   the answer the judge gave, in the form y_hat is
                           compared in (default: as it is); None: not usable

The rules return a ``Found``: found (dated expectations), impossible (a reason: the case leaves Task 2) or
open; the judge turns a case into found or leaves it open. Neither picks T0 or y_hat: step select does, the same way for every dataset (select.py).

What it can say about its cases (the default is below):

    JUDGE_MAJORITY         True: the judge's statements must give the y_hat of the rules too, so it reads those cases as well
                           (default False: it reads the open ones only)
    framing(case)          (answer_type, options) in which y and y_hat are compared
    outcome(case, cfg)     y in that form (default: the answer as it is)
    unit(case)             the unit a numeric answer is in: 1,000 when "142" stands for 142,000 (default:
                           what the question says, ``values.declared_unit``; else 1)
    expectations_needed(case)   the outside records to fetch for it, beside its market match:
                           {"kalshi": (series, month) pairs, "steo": months} (default: none). Asked by
                           stage questions, step expectations, which fetches them
    known(case)            the day the outcome became known (default T1): T0 is before it. An earlier day than T1 only with
                           evidence: a settled price, a day of publication
    fixed_t0(case)         a T0 the dataset sets (default None: step select picks it)
    latest_date(case, cfg, known)   the last date of a document given to the judge (default: buffer_days
                           before ``known``)
"""

from dataclasses import dataclass, field

from dataset_creation import registry
from dataset_creation.schema import Case
from utils.normalize import shift

FOUND, IMPOSSIBLE, OPEN = "found", "impossible", "open"


@dataclass
class Expectation:
    """What was expected on a day, and where it says so."""

    date: str
    value: str | None              # the expected answer; None: that day's source favours none (a tie)
    #                                (step select puts it in the form and unit of y)
    doc_id: str
    kind: str                      # market (its price) | forecast (a published or stated one) | statement (of the judge)
    quote: str = ""                # of a record whose numbers are not in the case; empty for a market that is the question itself, and for a statement of the judge
    probability: float | None = None     # the probability the source gives the value
    y_probability: float | None = None   # and the one it gives y, when it prices every answer
    wrong: bool | None = None      # set by the rules when comparing the value with y is not enough (a
    #                                range); None: step select compares them
    raw: str | None = None         # the value as it was stated, kept by step select when it changes ``value``


@dataclass
class Found:
    status: str                    # FOUND | IMPOSSIBLE | OPEN
    expectations: list[Expectation] = field(default_factory=list)
    records: bool = False          # True: each is what was expected from its day until the next one (a market's favourite, a published
    #                                forecast); False: statements of single documents, which count together (the judge's)
    reason: str | None = None      # why it is impossible
    info: dict = field(default_factory=dict)   # of the judge: its documents, passages and grades (report.py ``judge_row``); of the rules: what they looked at, in no file
    known: str | None = None       # the day the outcome became known, when the rules saw that it was before ``Hooks.known``

    def __post_init__(self):
        if self.status not in (FOUND, IMPOSSIBLE, OPEN):
            raise ValueError(f"status {self.status!r}")
        if self.status == FOUND and not self.expectations:
            raise ValueError("found without expectations")
        if self.status == IMPOSSIBLE and not self.reason:
            raise ValueError("impossible without a reason")


def found(expectations: list[Expectation], records: bool = False, **info) -> Found:
    return Found(FOUND, expectations, records, info=info)


def impossible(reason: str, **info) -> Found:
    return Found(IMPOSSIBLE, reason=reason, info=info)


def still_open(**info) -> Found:
    return Found(OPEN, info=info)


def default_question(case: Case) -> dict:
    """The default question of the judge: the question and how it is resolved (HTML tags removed)."""
    return {"question": case.question.strip(), "criteria": case.plain_criteria() or "(not given)"}


class Hooks(registry.DatasetHooks):
    MODULE = "reference"
    JUDGE_MAJORITY = False

    @staticmethod
    def rules(case: Case, cfg: dict, docs: dict) -> Found:
        return still_open()

    @staticmethod
    def judge_question(case: Case) -> dict | None:
        return default_question(case)

    @staticmethod
    def search_query(case: Case, asked: str) -> str:
        return case.question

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
    def fixed_t0(case: Case) -> str | None:
        return None

    @staticmethod
    def latest_date(case: Case, cfg: dict, known: str) -> str | None:
        return shift(known, -int(cfg["buffer_days"]))
