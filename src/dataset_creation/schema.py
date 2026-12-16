"""The record every stage reads and writes: one ``Case`` per JSONL line.

Stages fill the case in order; a field a stage has not reached yet is None or empty.

    source     case_id .. post_t0_docs, meta
    reference  reference, t0, deviation
    corpus     pre_t0_doc_ids (the per-case corpus D_c; texts in the corpus store)
    causes     causes
    relevance  causes[*].gold_doc_ids, gold_doc_ids
"""

from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class Doc:
    doc_id: str
    text: str
    title: str = ""
    url: str = ""
    published: str | None = None   # declared publication date (YYYY-MM-DD)
    crawled: str | None = None     # first crawl / capture / download date
    source: str = ""               # outlet or corpus
    role: str = ""                 # "pre_t0" | "post_t0"

    @property
    def available(self) -> str | None:
        """Availability date = max(published, crawled): a page crawled after T0 is not pre-T0."""
        dates = [d for d in (self.published, self.crawled) if d]
        return max(dates) if dates else None


@dataclass
class Reference:
    """The reference prediction y_hat: never generated, always quoted from a dated pre-T0 document."""

    value: str
    kind: str                      # consensus | poll | market | guidance | plan | favourite | ...
    doc_id: str                    # the pre-T0 document that states it
    quote: str                     # the sentence that states it
    date: str                      # that document's availability date; fixes T0
    verified: bool | None = None   # second-pass check that the quote states value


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
    question: str
    answer: str                    # y, the outcome at T1
    answer_type: str = ""
    background: str = ""
    resolution_criteria: str = ""
    t1: str | None = None          # resolution date
    question_start: str | None = None   # the source dataset's own question date
    t0: str | None = None          # set by the reference stage
    reference: Reference | None = None
    deviation: str | None = None   # how y differs from y_hat (categorical: "y != y_hat"; numeric: y - y_hat)
    post_t0_docs: list[Doc] = field(default_factory=list)    # outcome / explanation articles
    pre_t0_doc_ids: list[str] = field(default_factory=list)  # D_c
    causes: list[Cause] = field(default_factory=list)
    gold_doc_ids: list[str] = field(default_factory=list)    # G_c (Task 2); Task-1 gold lives in qrels
    meta: dict[str, Any] = field(default_factory=dict)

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
        d["post_t0_docs"] = [Doc(**x) for x in d.get("post_t0_docs", [])]
        d["causes"] = [Cause(**x) for x in d.get("causes", [])]
        return cls(**d)
