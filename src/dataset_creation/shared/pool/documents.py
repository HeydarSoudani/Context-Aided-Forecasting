"""The documents of a case from one day to another: one code for the stages reference, causes and relevance.

    with open_pool(ctx, cases) as pool:
        pool.own(case, start, end)          # the dataset's own documents of the case
        pool.articles(case, start, end)     # the articles chosen for it by topic
        pool.before(case, start, end)       # its own documents and every article of these days

No search and no ranking here: a case has the documents it has, and a stage names the days. What else a stage wants
of them (expectation words, a limit, the best first) is its own.

  articles  chosen by topic: for the judge of stage reference (stages/reference/search.py), and on the outcome for stage
            causes (stages/articles)
  before    the corpus of a case: by date only. No text is read for it
  dates     a document is dated by the day it was available (``schema.Doc.available``); both days count, None is
            no limit. An undated one is left out, unless it is available by design (Dr-CiK): such a document is
            there whatever the days, dated by the forecast date when it has no day of its own
  outcome   the documents the dataset marks as reporting the outcome are left out, with their copies among the articles,
            unless asked for (``outcome=True``: stage causes). ``Pool`` needs the cases with these documents
  copies    of an article published several times one is there, the case's own or the earliest between the two days, with
            the others (``Document.copies``). ``before`` knows them from the pool's index (``Entry.group``), ``articles``
            compares the texts
"""

from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

from dataset_creation.shared.pool.store import NEWS, Articles, Texts, read_index, selected_for
from dataset_creation.shared.text import same_text, title_key
from dataset_creation.schema import Case, Doc
from dataset_creation.windows import days_between


@dataclass
class Document:
    doc_id: str
    date: str
    source: str                    # own | corpus (an article of forecast-news)
    role: str                      # the dataset's role (own documents)
    title: str
    read: Callable[[], str] = field(repr=False)    # its text: read from the pool when it is asked for
    score: float = 0.0             # BM25 against the question (``articles``)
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
    def __init__(self, cases: Iterable[Case], docs: dict[str, Doc], chosen: Articles, corpus: dict[str, tuple[str, str]] | None = None):
        """``docs``: the dataset's documents; ``chosen``: the articles chosen by topic; ``corpus``: case_id -> the first
        and the last day of every article the pool holds for it (``before``)."""
        self.docs, self.index, self.corpus = docs, chosen.index, corpus or {}
        self.rows = {c.case_id: chosen.of.get(c.case_id) or [] for c in cases}
        self.outcomes = {c.case_id: {r.doc_id for r in c.docs if r.role == "outcome"} for c in cases}
        self.texts = Texts(self.index)

    def group(self, doc_id: str) -> str:
        """The same for the copies of one article."""
        return self.index[doc_id].group if doc_id in self.index else doc_id

    @cached_property
    def of_day(self) -> dict[str, list[str]]:
        """day -> the articles of the index."""
        out = defaultdict(list)
        for i, e in self.index.items():
            if e.part == NEWS and e.date:
                out[e.date].append(i)
        return out

    def _article(self, doc_id: str, day: str, score: float = 0.0) -> Document:
        return Document(doc_id, day, "corpus", "", self.index[doc_id].title, lambda: self.texts(doc_id), score)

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
        """The articles chosen for the case, by date, without copies and without those of ``skip`` and their copies."""
        left_out = {self.group(i) for i in set(skip) | (set() if outcome else self.outcomes[case.case_id])}
        return without_copies(self._article(i, day, float(score)) for i, day, score in self.rows[case.case_id]
                              if (start or day) <= day <= (end or day) and self.group(i) not in left_out)

    def outside(self, case: Case, start: str, end: str) -> int:
        """How many of its chosen articles are of another day."""
        return sum(not start <= day <= end for _, day, _ in self.rows[case.case_id])

    def before(self, case: Case, start: str, end: str) -> list[Document]:
        """Its own documents from ``start`` to ``end`` and every article of these days, by date, one of each group of copies."""
        held = self.corpus.get(case.case_id)
        if held and not held[0] <= start <= end <= held[1]:
            raise RuntimeError(f"{case.case_id}: asked for {start} .. {end}, but the pool holds {held[0]} .. {held[1]}: run stage articles again")
        left_out = {self.group(i) for i in self.outcomes[case.case_id]}
        found = sorted(self.own(case, start, end), key=lambda d: (d.date, d.doc_id))
        if held:
            found += (self._article(i, day) for day in days_between(start, end) for i in sorted(self.of_day.get(day, ())))
        first: dict[str, Document] = {}
        for d in found:
            group = self.group(d.doc_id)
            if group in left_out:
                continue
            if group in first:
                first[group].copies.append(d)
            else:
                first[group] = d
        return sorted(first.values(), key=lambda d: (d.date, d.doc_id))

    def __enter__(self) -> "Pool":
        return self

    def __exit__(self, *error) -> None:
        self.texts.close()


def open_pool(ctx, cases: list[Case]) -> Pool:
    """The pool of some cases of a stage's dataset (``ctx``: pipeline.context.StageContext), for a ``with`` block."""
    rows = selected_for(f"{ctx.dataset}/")
    rows = {c.case_id: rows[c.case_id] for c in cases if c.case_id in rows}
    corpus = {i: tuple(r["before"]) for i, r in rows.items() if r["before"]}
    chosen = {i: r["docs"] for i, r in rows.items()}
    ids = {r.doc_id for c in cases for r in c.docs} | {d[0] for docs in chosen.values() for d in docs}
    index = read_index(ids, {day for span in set(corpus.values()) for day in days_between(*span)})
    return Pool(cases, ctx.read_documents(), Articles(chosen, index), corpus)
