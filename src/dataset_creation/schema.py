"""The records every stage works on: ``Case`` and ``Doc`` (documents.jsonl).

Stage questions fills the dataset's own fields, leaves what the dataset lacks empty and writes the cases
(0_questions/<dataset>/cases.jsonl). Later stages fill the rest in order; each writes only what it filled,
one row per case (<stage>.jsonl), and the case is put together again when it is read
(pipeline/context.py).

    questions  case_id .. intermediate, meta; the documents
    corpus     status and reason of a case the news cannot serve (excluded.jsonl); the text of documents named by URL only
               (1_corpus/<dataset>/documents.jsonl); a case's coverage is in 1_corpus/coverage.jsonl, and later stages do not get it
    reference  reference, t0, meta["reference"] (y, outcome_known_date)
    causes     causes, with their developments
    relevance  pre_t0_doc_ids (those it judged), gold_copies, the gold_doc_ids of every target (a cause, a development) and of the case
    release    meta["release"]: the counts of its corpus. Which documents are in it: stages/release/read.py
    human      nothing: it only measures

Every case is a Task-1 case. ``status`` says where it is on the way to Task 2: ``kept`` (still on it), ``pending``
(not finished: it waits for an LLM or a person) or ``excluded``; ``reason`` why, "<stage>/<reason>"
("reference/expectation_right"). A stage works on kept cases only. The reasons: ``MERGED``.

What is empty is not written: a field that is missing in a file has its default. Nor is what the ``case_id`` says: the dataset, the
split and the source's own id.
"""

import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any

# What the answer is. Stage reference defines "y differs from y_hat" per type. "multi": several of
# the options came true; the answer is a JSON list of them, in the order of the options.
ANSWER_TYPES = ("binary", "mcq", "multi", "entity", "numeric", "range", "timeframe", "time_series", "text")

# The role a dataset gives a document for a case. Stage questions records it and does not
# interpret it: whether a document is before or after T0 is decided later.
#   outcome      reports or resolves the outcome
#   supporting   the dataset's own relevant / evidence document
#   distractor   the dataset's own non-relevant document
#   unlabelled   attached to the case without a relevance label
ROLES = ("outcome", "supporting", "distractor", "unlabelled")

KEPT, PENDING, EXCLUDED = "kept", "pending", "excluded"   # ``Case.status``

#: The reasons of a case that is not finished; every other one is final.
UNFINISHED = ("waiting_for_llm", "judge_failed", "y_hat_not_confirmed", "not_checked_yet")

#: The reason that is saved -> the exact ones it stands for; one that is not here is saved as it is. The exact one is in the
#: counts of the steps (funnel.json), in judge.jsonl of stage reference for a case an LLM read, and in the case's file of the stages after it.
MERGED = {
    "bad_question": ("no_question", "binary_answer_not_yes_no", "answer_not_in_options", "multi_answer_unparseable", "numeric_answer_unparseable",
                     "time_series_answer_unparseable", "no_resolution_date", "question_start_after_t1"),
    "expectation_right": ("expectation_right_throughout",),
    "no_expectation": ("open", "no_market_prices", "no_daily_prices", "market_opened_too_late", "no_valid_t0", "too_few_documents",
                       "no_prevailing_view", "weak_favourite", "no_majority_view"),
    "not_comparable": ("answer_not_comparable", "value_not_comparable", "name_unclear", "several_answers", "answer_not_in_market",
                       "answer_disagrees_with_market", "conversion_does_not_give_y"),
}
_SAVED_AS = {exact: saved for saved, all_of_it in MERGED.items() for exact in all_of_it}


def saved_reason(reason: str) -> str:
    """The reason as it is saved, of an exact one (or of a saved one: itself), with or without its stage."""
    stage, cut, name = reason.rpartition("/")
    return stage + cut + _SAVED_AS.get(name, name)


def filled(d: dict, always: tuple[str, ...] = ()) -> dict:
    """``d`` without what is empty (None, "", [], {}, False), but for the keys in ``always``. A zero stays."""
    return {k: v for k, v in d.items() if k in always or not (v is None or v is False or v == "" or v == [] or v == {})}


# Version of the rule of ``Doc.available``: results that depend on documents' dates (the search in
# forecast-news) record it, and are made again when it changes.
# 2: a publication date later than the crawl date is ignored.
DATE_RULE = 2


@dataclass
class Doc:
    doc_id: str                    # "<dataset>/<local id>"
    text: str = ""                 # empty when the release gives no text (to be fetched)
    title: str = ""
    url: str = ""
    published: str | None = None   # declared publication date (YYYY-MM-DD)
    crawled: str | None = None     # first crawl / capture / download date
    available_by_design: bool = False   # undated, but the dataset declares it available at forecast time (Dr-CiK, whose documents are generated)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> str | None:
        """Availability date = max(published, crawled): a page crawled after T0 is not pre-T0.

        A publication date later than the crawl date is ignored: a page cannot be published after it
        was crawled, so such a date is the site's "modified" stamp or an error (forecast-news has
        2022 articles dated 2025 or 2043 that way), and the crawl date stands.
        None = undated: the document enters a corpus only if ``available_by_design``.
        """
        if self.published and self.crawled and self.published > self.crawled:
            return self.crawled
        dates = [d for d in (self.published, self.crawled) if d]
        return max(dates) if dates else None

    def to_dict(self) -> dict:
        d = asdict(self)
        return filled({**d, "meta": filled(d["meta"])}, always=("doc_id",))


@dataclass
class DocRef:
    """A document attached to a case, with the role the dataset gives it."""

    doc_id: str
    role: str = "unlabelled"       # one of ROLES


@dataclass
class Reference:
    """The reference prediction y_hat: never generated, always stated by a dated pre-T0 document."""

    value: str
    kind: str                      # market (its price) | forecast (a published or stated one) | statement (documents, as the judge read them)
    doc_id: str                    # the pre-T0 document that states it ("polymarket/<slug>" for a market price)
    quote: str                     # the sentence that states it (a market: the prices that day); empty when the question is the market itself (its prices are in the case), and when the judge read it (judge.jsonl names its passage)
    date: str                      # that document's availability date (a market: the day of the price); fixes T0
    support: float | None = None   # how strong it was: a market's price, of statements the share of the documents that say it; a forecast has none, unless it gives a probability
    statements: int | None = None  # of statements: how many documents say it


@dataclass
class Evidence:
    """A sentence of a document that says a cause, copied exactly (checked by code)."""

    doc_id: str
    quote: str
    date: str | None = None        # the document's availability date


# Where a target is from: a cause is stated by a document; a development is one of the others (``Development.origin``).
ORIGINS = ("stated", "both", "annotated", "hypothesised")

NO_LABEL = "no_label"   # in counts: a cause without ``explains_deviation``


@dataclass
class Development:
    """Something that came before a cause and led to it or was an early sign of it, as an LLM proposes it. It counts once
    a document from before T0 reports it (stage relevance)."""

    development_id: str            # "<cause_id>.D1"
    text: str
    origin: str                    # hypothesised: an LLM proposed it, no document was read for it | annotated: an event of the
    #                                dataset's annotations, linked to the cause by an LLM | both
    link: str = ""                 # how it led to the cause or pointed to it, in one sentence
    after_t0: str = ""             # a day after T0 its text names (stages/causes/dates.py): then it is no target
    gold_doc_ids: list[str] = field(default_factory=list)    # pre-T0 docs with r(d, v) = 1
    lead: str = ""                 # of an annotated one, the id of the event (shared/leads.py)


@dataclass
class Cause:
    """Why y came true, as a document published after the outcome says. It may have happened after T0; what could be found at T0 are the ``targets`` of the case."""

    cause_id: str                  # "K1", the most important first
    text: str                      # one sentence, not a restatement of the outcome
    evidence: list[Evidence] = field(default_factory=list)
    sources: int = 0               # documents that state it, the same sentence in several counted once
    explains_deviation: str = ""   # yes | no (it does not speak against y_hat; kept, to be told apart) | "" (the model left it out)
    after_t0: str = ""             # a day after T0 its text names: then it is no target
    reason: str = ""               # of that label (the LLM's; only to read)
    developments: list[Development] = field(default_factory=list)
    gold_doc_ids: list[str] = field(default_factory=list)    # pre-T0 docs that report the cause itself
    annotated: bool = False        # quoted from the dataset's own statement of why

    def targets(self) -> list["Target"]:
        """Itself, then its developments; none that names a day after T0."""
        return [*([Target(self.cause_id, self.text, "stated")] if not self.after_t0 else []),
                *(Target(d.development_id, d.text, d.origin) for d in self.developments if not d.after_t0)]


@dataclass(frozen=True)
class Target:
    """What stage relevance looks for before T0: a cause or a development."""

    target_id: str                 # the id of the cause or the development
    text: str
    origin: str                    # one of ORIGINS


def _cause(d: dict) -> Cause:
    developments = [Development(**v) for v in d.get("developments", [])]
    return Cause(**{**d, "evidence": [Evidence(**e) for e in d.get("evidence", [])], "developments": developments})


@dataclass
class Case:
    case_id: str                   # "<dataset>/<split>/<source id>"
    question: str                  # empty when the dataset has none (the case then leaves Task 2)
    answer: str                    # y, the outcome at T1 (a JSON list for time_series)
    answer_type: str = ""          # one of ANSWER_TYPES
    options: list[str] = field(default_factory=list)   # mcq / range / binary choices
    background: str = ""
    resolution_criteria: str = ""
    t1: str | None = None          # resolution date
    question_start: str | None = None   # the dataset's own question / forecast date
    docs: list[DocRef] = field(default_factory=list)   # the dataset's documents for this case
    intermediate: dict[str, Any] = field(default_factory=dict)   # the dataset's reasoning: graphs, events, causes
    derived: list[str] = field(default_factory=list)   # fields of this case that are not the release's
    t0: str | None = None          # set by the reference stage
    reference: Reference | None = None
    pre_t0_doc_ids: list[str] = field(default_factory=list)  # the documents from before T0 that stage relevance judged, a part of D_c (stages/release/read.py)
    causes: list[Cause] = field(default_factory=list)
    gold_doc_ids: list[str] = field(default_factory=list)    # G_c (Task 2)
    gold_copies: dict[str, list[str]] = field(default_factory=dict)   # gold document -> its copies among the case's documents (not in the corpus)
    status: str = KEPT             # KEPT | PENDING | EXCLUDED: on the way to Task 2?
    reason: str | None = None      # "<stage>/<reason>" when it is not kept
    meta: dict[str, Any] = field(default_factory=dict)       # other dataset fields

    @property
    def dataset(self) -> str:
        return self.case_id.split("/", 1)[0]

    @property
    def split(self) -> str:
        return self.case_id.split("/", 2)[1]

    @property
    def source_id(self) -> str:
        """The question's id in its dataset."""
        return self.case_id.split("/", 2)[-1]

    @property
    def kept(self) -> bool:
        """Is it still on the way to Task 2?"""
        return self.status == KEPT

    def leave(self, stage: str, reason: str) -> None:
        """It leaves the way to Task 2 at this stage, for good or until it is finished; it stays a Task-1 case."""
        self.status, self.reason = PENDING if reason in UNFINISHED else EXCLUDED, f"{stage}/{reason}"

    def outcome_of(self, row: dict) -> None:
        """Takes over the status and the reason of a row a stage wrote; one without a status is kept."""
        self.status, self.reason = row.get("status", KEPT), row.get("reason")

    def decision(self) -> dict:
        """The status and the reason, as they are saved."""
        return {"status": self.status, "reason": self.reason and saved_reason(self.reason)}

    def doc_ids(self) -> list[str]:
        return [r.doc_id for r in self.docs]

    def plain_criteria(self) -> str:
        """How the question is resolved, on one line, without HTML tags."""
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", self.resolution_criteria or "")).strip()

    def targets(self) -> list[Target]:
        return [t for c in self.causes for t in c.targets()]

    def to_dict(self) -> dict:
        d = asdict(self) | self.decision()
        return filled({**d, "intermediate": filled(d["intermediate"]), "meta": filled(d["meta"])},
                      always=("case_id", "question", "answer", "status"))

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
        d["causes"] = cls.causes_from(d.get("causes", []))
        return cls(**d)

    @staticmethod
    def causes_from(rows: list[dict]) -> list[Cause]:
        return [_cause(x) for x in rows]
