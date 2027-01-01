"""The documents of a case: one group, chosen in one way for the stages reference, causes and relevance.

    pool = open_pool(ctx)
    pool.documents(case, start, end)     # its own documents and every usable article of these days
    pool.own(case, start, end)           # its own documents only
    pool.n_articles(start, end)          # how many articles these days have, copies counted; nothing is read

The group of a case are its own documents and every usable article of some days (windows.py), chosen by date only: this is the corpus of
the case. Which of them an LLM judges is chosen from the group afterwards (shared/search_space/select.py). What differs between the stages:
the days, whether they may read what reports the outcome and, in Dr-CiK, the roles.

  dates     a document is dated by the day it was available (``schema.Doc.available``); both days count, None is
            no limit. An undated one is left out, unless it is available by design (Dr-CiK): such a document is
            there whatever the days, dated by the forecast date when it has no day of its own
  outcome   the documents the dataset marks as reporting the outcome are left out, with their copies among the articles,
            unless asked for (``outcome=True``: stage causes)
  copies    of an article published several times one is there, the case's own or the earliest of the days, with the others
            (``Document.copies``). Two documents are copies when they have the same normalised URL, the same text of at least 50
            words (utils/copies.py), or the same title and nearly the same text (shared/text.py)

A text is read when it is asked for (``Document.text``) and not kept.
"""

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import Callable

from dataset_creation.schema import Case, Doc
from dataset_creation.shared.pool import store
from dataset_creation.shared.text import same_words, title_key, words_of
from dataset_creation.windows import days_between

DAYS_KEPT = 120    # days of articles (without their texts) held at once
WORDS_KEPT = 5000  # texts whose words are held at once: titles that come back are compared again and again


@dataclass
class Document:
    doc_id: str
    date: str
    source: str                    # own | corpus (an article of forecast-news)
    role: str                      # the dataset's role (own documents)
    title: str
    read: Callable[[], str] = field(repr=False)    # its text, read when it is asked for
    chars: int | None = None       # the length of its text, when it is known without reading it
    title_key: str = ""
    keys: tuple[str, ...] = field(default=(), repr=False)    # ``store.keys``
    copies: list["Document"] = field(default_factory=list)   # the later ones

    @property
    def text(self) -> str:
        return self.read().strip()


def day_of(doc: Doc, case: Case) -> str | None:
    """A document's availability date; an undated one available by design is available at the
    forecast date (``question_start``)."""
    return doc.available or (case.question_start if doc.available_by_design else None)


class Copies:
    """The documents of one case that came by: of which of them is a new one a copy?"""

    def __init__(self, words: Callable[[Document], set[str]]):
        self.words = words
        self.of_key: dict[str, Document] = {}
        self.of_title: dict[str, list[Document]] = {}

    def first(self, d: Document) -> Document:
        """The first document that is the same; ``d`` itself when there is none."""
        found = next((self.of_key[k] for k in d.keys if k in self.of_key), None)
        same = self.of_title.setdefault(d.title_key, [])
        if found is None and same and d.chars != 0:
            words = self.words(d)
            found = next((s for s in same if same_words(self.words(s), words)), None)
        for k in d.keys:
            self.of_key.setdefault(k, found or d)
        if found is None and d.chars != 0:   # without a text there is nothing to compare
            same.append(d)
        return found or d


def _content(entry: store.Entry) -> str:
    return store.read_row(entry)["content"] or ""


class Pool:
    def __init__(self, docs: dict[str, Doc], news: bool = True):
        """``docs``: the dataset's documents; ``news``: does it read articles? (Dr-CiK: its own documents only)"""
        self.docs, self.news = docs, news
        self._days: dict[str, list[store.Entry]] = {}
        self._counts: dict[str, int] = {}
        self._words: dict[str, set[str]] = {}

    def _of_day(self, day: str) -> list[store.Entry]:
        if day not in self._days:
            if len(self._days) >= DAYS_KEPT:
                del self._days[next(iter(self._days))]
            self._days[day] = store.read_day(day)
        return self._days[day]

    def articles(self, start: str, end: str) -> Iterator[store.Entry]:
        """Every usable article from ``start`` to ``end``, copies too. None of a dataset without news."""
        for day in days_between(start, end) if self.news and start <= end else ():
            yield from (e for e in self._of_day(day) if start <= e.date <= end)

    def n_articles(self, start: str, end: str) -> int:
        """How many these are, from what each day was stored with."""
        n = 0
        for day in days_between(start, end) if self.news and start <= end else ():
            if day not in self._counts:
                self._counts[day] = store.n_articles(day)
            n += self._counts[day]
        return n

    def _words_of(self, d: Document) -> set[str]:
        if d.doc_id not in self._words:
            if len(self._words) >= WORDS_KEPT:
                del self._words[next(iter(self._words))]
            self._words[d.doc_id] = words_of(d.text)
        return self._words[d.doc_id]

    def _own(self, doc: Doc, day: str, role: str) -> Document:
        text = doc.text.strip()
        return Document(doc.doc_id, day, "own", role, doc.title, lambda: doc.text, len(text), title_key(doc.title, doc.doc_id), store.keys(doc.url, text))

    def own(self, case: Case, start: str | None = None, end: str | None = None, outcome: bool = False,
            roles: Collection[str] | None = None) -> list[Document]:
        """The case's own documents with text, in the order of the dataset; copies are not looked for. ``roles``: only these."""
        out = []
        for ref in case.docs:
            doc = self.docs.get(ref.doc_id)
            day = day_of(doc, case) if doc and doc.text.strip() else None
            if day is None or (ref.role == "outcome" and not outcome) or (roles is not None and ref.role not in roles):
                continue
            if doc.available_by_design or (start or day) <= day <= (end or day):
                out.append(self._own(doc, day, ref.role))
        return out

    def documents(self, case: Case, start: str, end: str, outcome: bool = False, roles: Collection[str] | None = None) -> list[Document]:
        """Its own documents and every usable article from ``start`` to ``end``, by date, of the copies of one only the first."""
        copies, left_out = Copies(self._words_of), []
        if not outcome:   # first, so that their copies are found; also by the URL of one without a text or a date
            left_out = [self._own(self.docs[r.doc_id], "", r.role) for r in case.docs if r.role == "outcome" and r.doc_id in self.docs]
            for d in left_out:
                copies.first(d)
        skip = {id(d) for d in left_out}

        def candidates() -> Iterable[Document]:
            yield from sorted(self.own(case, start, end, outcome, roles), key=lambda d: (d.date, d.doc_id))
            for e in self.articles(start, end):
                yield Document(e.doc_id, e.date, "corpus", "", e.title, partial(_content, e), e.chars, e.title_key, e.keys)
        out = []
        for d in candidates():
            first = copies.first(d)
            if first is d:
                out.append(d)
            elif id(first) not in skip and first.doc_id != d.doc_id:   # an article can be one of the case's own documents
                first.copies.append(d)
        return sorted(out, key=lambda d: (d.date, d.doc_id))


def open_pool(ctx) -> Pool:
    """The pool of a stage's dataset (``ctx``: pipeline.context.StageContext)."""
    return Pool(ctx.read_documents(), bool(ctx.cfg["news"].get("use", True)))


class Lookup:
    """Single documents by their id, the dataset's own and the stored articles."""

    def __init__(self, docs: dict[str, Doc], ids: Collection[str] = (), days: Iterable[str] | None = None):
        self.docs, self.entries, self._missing = docs, {}, set()
        self.find(ids, days)

    def find(self, ids: Collection[str], days: Iterable[str] | None = None) -> None:
        """Looks articles up, all at once: every look-up reads the index of many days."""
        wanted = {i for i in ids if i not in self.docs} - set(self.entries) - self._missing
        self.entries |= store.find(wanted, days)
        if days is None:
            self._missing |= wanted - set(self.entries)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self.docs or doc_id in self.entries

    def row(self, doc_id: str) -> dict:
        """The document as an article is stored (store.py)."""
        if doc_id in self.docs:
            d = self.docs[doc_id]
            return {"id": d.doc_id, "title": d.title, "content": d.text, "date": d.available, "url": d.url,
                    "part": doc_id.split("/", 1)[0], "available_by_design": d.available_by_design}
        return store.read_row(self.entries[doc_id])
