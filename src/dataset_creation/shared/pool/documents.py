"""The documents of a case from one day to another: one code for the stages reference, causes and relevance.

    with open_pool(ctx, cases) as pool:
        pool.own(case, start, end)          # the dataset's own documents of the case
        pool.articles(case, start, end)     # the forecast-news articles stage articles selected for it
        pool.documents(case, start, end)    # both

No search and no ranking: a case has the documents it has, and a stage names the days. What else a stage wants
of them (expectation words, a limit, the best first) is its own.

  dates     a document is dated by the day it was available (``schema.Doc.available``); both days count, None is
            no limit. An undated one is left out, unless it is available by design (Dr-CiK): such a document is
            in the pool whatever the days, dated by the forecast date when it has no day of its own
  outcome   the documents the dataset marks as reporting the outcome are left out, also as selected articles,
            unless asked for (``outcome=True``: stage causes). ``Pool`` needs the cases with these documents
  copies    of an article published several times (same title and text) the earliest between the two days, with
            the others (``Document.copies``)
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

from dataset_creation.shared.pool.store import Texts, pool_index, selected_for
from dataset_creation.shared.text import same_text, title_key
from dataset_creation.schema import Case, Doc


@dataclass
class Document:
    doc_id: str
    date: str
    source: str                    # own | corpus (an article of the pool)
    role: str                      # the dataset's role (own documents)
    title: str
    read: Callable[[], str] = field(repr=False)    # its text: read from the pool when it is asked for
    score: float = 0.0             # BM25 of stage articles, against the question (articles)
    copies: list["Document"] = field(default_factory=list)   # the later ones

    @cached_property
    def text(self) -> str:
        return self.read().strip()

    @property
    def best_score(self) -> float:
        """The best score of its copies and its own."""
        return max(d.score for d in (self, *self.copies))


def day_of(doc: Doc, case: Case) -> str | None:
    """A document's availability date; an undated one available by design is available at the
    forecast date (``question_start``)."""
    return doc.available or (case.question_start if doc.available_by_design else None)


def without_copies(documents: Iterable[Document]) -> list[Document]:
    """The documents by date, of the copies of one only the earliest."""
    out: list[Document] = []
    of_title: dict[str, list[Document]] = {}
    for d in sorted(documents, key=lambda d: (d.date, d.doc_id)):
        have = of_title.setdefault(title_key(d.title, d.doc_id), [])
        first = next((h for h in have if same_text(h.text, d.text)), None)
        if first is None:
            have.append(d)
            out.append(d)
        else:
            first.copies += [d, *d.copies]
    return out


class Pool:
    def __init__(self, cases: Iterable[Case], docs: dict[str, Doc], selected: dict[str, dict]):
        """``docs``: the dataset's documents; ``selected``: case_id -> its row of selected.jsonl (store.selected_for)."""
        self.docs = docs
        self.rows = {c.case_id: [r for r in (selected.get(c.case_id) or {}).get("docs") or [] if r[1]] for c in cases}
        self.outcomes = {c.case_id: {r.doc_id for r in c.docs if r.role == "outcome"} for c in cases}
        self.index = pool_index({r[0] for rows in self.rows.values() for r in rows})
        self.texts = Texts(self.index)

    def own(self, case: Case, start: str | None = None, end: str | None = None, outcome: bool = False) -> list[Document]:
        """The case's own documents with text, in the order of the dataset; copies are not looked for."""
        out = []
        for ref in case.docs:
            doc = self.docs.get(ref.doc_id)
            day = day_of(doc, case) if doc and doc.text.strip() else None
            if day is None or (ref.role == "outcome" and not outcome):
                continue
            if doc.available_by_design or (start or day) <= day <= (end or day):
                out.append(Document(doc.doc_id, day, "own", ref.role, doc.title, lambda doc=doc: doc.text))
        return out

    def articles(self, case: Case, start: str | None = None, end: str | None = None, outcome: bool = False,
                 skip: Collection[str] = ()) -> list[Document]:
        """The articles selected for the case, by date, without copies and without those of ``skip``."""
        left_out = set(skip) | (set() if outcome else self.outcomes[case.case_id])
        return without_copies(Document(i, day, "corpus", "", self.index[i].title, lambda i=i: self.texts(i), float(score))
                              for i, day, score, *_ in self.rows[case.case_id]
                              if i in self.index and i not in left_out and (start or day) <= day <= (end or day))

    def outside(self, case: Case, start: str, end: str) -> int:
        """How many of its selected articles are of another day."""
        return sum(i in self.index and not start <= day <= end for i, day, *_ in self.rows[case.case_id])

    def documents(self, case: Case, start: str | None = None, end: str | None = None, outcome: bool = False) -> list[Document]:
        """Its own documents and its articles, by date, without copies."""
        own = self.own(case, start, end, outcome)
        return without_copies(own + self.articles(case, start, end, outcome, {d.doc_id for d in own}))

    def __enter__(self) -> "Pool":
        return self

    def __exit__(self, *error) -> None:
        self.texts.close()


def open_pool(ctx, cases: list[Case]) -> Pool:
    """The pool of some cases of a stage's dataset (``ctx``: pipeline.context.StageContext), for a ``with`` block."""
    return Pool(cases, ctx.read_documents(), selected_for(f"{ctx.dataset}/"))
