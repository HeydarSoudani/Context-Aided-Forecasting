"""The records every stage works on: ``Case`` and ``Doc`` (documents.jsonl).

Stage source fills the dataset's own fields, leaves what the dataset lacks empty and writes the cases
(0_source/<dataset>/cases.jsonl). Later stages fill the rest in order; each writes only what it filled,
one row per case (<stage>.jsonl), and the case is put together again when it is read
(pipeline/context.py).

    source     case_id .. intermediate, meta; the documents
    corpus     meta["coverage"]
    reference  reference, t0, deviation, meta["reference"]
    causes     causes
    relevance  pre_t0_doc_ids, causes[*].gold_doc_ids, gold_doc_ids
    filter     meta["difficulty"]

Every case is a Task-1 case. ``task2_excluded`` names the stage and reason that took
it out of Task 2 ("reference/no_deviation"); unset means it is still on the way.
"""

from dataclasses import asdict, dataclass, field, fields
from typing import Any

# What the answer is. Stage reference defines "y differs from y_hat" per type. "multi": several of
# the options came true; the answer is a JSON list of them, in the order of the options.
ANSWER_TYPES = ("binary", "mcq", "multi", "entity", "numeric", "range", "timeframe", "time_series", "text")

# The role a dataset gives a document for a case. Source records it and does not
# interpret it: whether a document is before or after T0 is decided later.
#   outcome      reports or resolves the outcome
#   supporting   the dataset's own relevant / evidence document
#   distractor   the dataset's own non-relevant document
#   unlabelled   attached to the case without a relevance label
ROLES = ("outcome", "supporting", "distractor", "unlabelled")

# Version of the rule of ``Doc.available``: results that depend on documents' dates (the forecast-news
# selection, the selection recall's lookup) record it, and are made again when it changes.
# 2: a publication date later than the crawl date is ignored.
DATE_RULE = 2


@dataclass
class Doc:
    doc_id: str                    # "<dataset>/<local id>"
    text: str = ""                 # empty when the release gives no text (to be fetched)
    title: str = ""
    url: str = ""
    source: str = ""               # outlet or host
    published: str | None = None   # declared publication date (YYYY-MM-DD)
    crawled: str | None = None     # first crawl / capture / download date
    synthetic: bool = False        # generated text, not a real publication
    available_by_design: bool = False   # undated, but the dataset declares it available at forecast time
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> str | None:
        """Availability date = max(published, crawled): a page crawled after T0 is not pre-T0.

        A publication date later than the crawl date is ignored: a page cannot be published after it
        was crawled, so such a date is the site's "modified" stamp or an error (forecast-news has
        2022 articles dated 2025 or 2043 that way), and the crawl date stands.
        None = undated: the document enters a pre-T0 pool only if ``available_by_design``.
        """
        if self.published and self.crawled and self.published > self.crawled:
            return self.crawled
        dates = [d for d in (self.published, self.crawled) if d]
        return max(dates) if dates else None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DocRef:
    """A document attached to a case, with the role the dataset gives it."""

    doc_id: str
    role: str = "unlabelled"       # one of ROLES
    note: str = ""                 # the dataset's own finer label (distractor subtype, evidence set)


@dataclass
class Reference:
    """The reference prediction y_hat: never generated, always quoted from a dated pre-T0 document."""

    value: str
    kind: str                      # consensus | poll | market | guidance | plan | favourite | ...
    doc_id: str                    # the pre-T0 document that states it ("polymarket/<slug>" for a market price)
    quote: str                     # the sentence that states it (for a market: the price that day)
    date: str                      # that document's availability date (a market: the day of the price); fixes T0
    probability: float | None = None   # the probability the source gives y_hat (a market price), if any
    source: str = ""               # own (the dataset's document) | corpus (forecast-news) | market | official (a published forecast)
    holder: str = ""               # who holds the expectation (analysts, bookmakers, the company, ...)


@dataclass
class Cause:
    cause_id: str
    text: str                                  # a development, not a restatement of the outcome
    evidence_doc_ids: list[str] = field(default_factory=list)   # post-T0 docs it was extracted from
    knowable_at_t0: bool | None = None         # False -> kept as a hindsight distractor
    gold_doc_ids: list[str] = field(default_factory=list)       # pre-T0 docs with r(d, k) = 1


@dataclass
class Case:
    case_id: str                   # "<dataset>/<split>/<source id>"
    dataset: str
    split: str
    question: str                  # empty when the dataset has none (the case is then removed)
    answer: str                    # y, the outcome at T1 (a JSON list for time_series)
    answer_type: str = ""          # one of ANSWER_TYPES
    options: list[str] = field(default_factory=list)   # mcq / range / binary choices
    background: str = ""
    resolution_criteria: str = ""
    t1: str | None = None          # resolution date
    question_start: str | None = None   # the dataset's own question / forecast date
    docs: list[DocRef] = field(default_factory=list)   # the dataset's documents for this case
    intermediate: dict[str, Any] = field(default_factory=dict)   # the dataset's reasoning: graphs, events, causes
    derived: list[str] = field(default_factory=list)   # fields we built, not given by the dataset
    t0: str | None = None          # set by the reference stage
    reference: Reference | None = None
    deviation: str | None = None   # how y differs from y_hat (categorical: "y != y_hat"; numeric: y - y_hat)
    pre_t0_doc_ids: list[str] = field(default_factory=list)  # the judged pre-T0 pool of the case
    causes: list[Cause] = field(default_factory=list)
    gold_doc_ids: list[str] = field(default_factory=list)    # G_c (Task 2)
    task2_excluded: str | None = None                        # "<stage>/<reason>"; None = eligible
    meta: dict[str, Any] = field(default_factory=dict)       # other dataset fields

    def doc_ids(self, role: str | None = None) -> list[str]:
        return [r.doc_id for r in self.docs if role is None or r.role == role]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Case":
        d = dict(d)
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown Case fields {sorted(unknown)}")
        if d.get("reference") is not None:
            d["reference"] = Reference(**d["reference"])
        d["docs"] = [DocRef(**x) for x in d.get("docs", [])]
        d["causes"] = [Cause(**x) for x in d.get("causes", [])]
        return cls(**d)
