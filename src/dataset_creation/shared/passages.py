"""A passage: a document of a case, or a part of a long one, as a passage judge reads it, and what came of it. One record for the
stages reference, causes and relevance; each adds its own fields (reference: judge.py, causes: contract.py,
relevance: ``Pair`` of work.py).

The judge reads whole texts. One longer than ``PART_CHARS`` is split at its paragraphs, and each part is a passage (``parts_of``,
``passages_of``); what came of the document is put together from its parts, by the stage. The text is read when it is asked for,
and not kept: a case can have tens of thousands of passages.

In judge.jsonl a passage of a grade below ``TO_READ`` has no row of its own: ``below`` names it by grade. ``place`` says which passage it is.
"""

import re
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from functools import partial

from dataset_creation.shared.pool.documents import Document
from dataset_creation.pipeline.prompts import quoted

PART_CHARS = 12_000   # 98% of the articles are shorter
TO_READ = 2           # the grades with a row of their own in judge.jsonl
_PLACE = re.compile(r"^(.+) part (\d+)/(\d+)$")


@dataclass
class Passage:
    doc_id: str
    date: str | None
    source: str                    # own (the dataset's document of the case) | corpus (forecast-news) | annotation (the dataset's evidence statements)
    role: str                      # the dataset's role (own documents)
    title: str
    body: str | Callable[[], str] = field(repr=False)   # what the judge reads, or what reads it
    answer: object = None          # the ``Answer`` of the step; None: not asked, or the call failed
    used: str = ""                 # what came of it: the step's own words
    part: int = 1                  # of ``parts`` of its document
    parts: int = 1

    @property
    def text(self) -> str:
        return self.body if isinstance(self.body, str) else self.body()

    @property
    def shown_title(self) -> str:
        return self.title or "(no title)"

    @property
    def place(self) -> str:
        """The id of its document, and which part of it."""
        return self.doc_id if self.parts == 1 else f"{self.doc_id} part {self.part}/{self.parts}"

    def has(self, quote: str | None) -> bool:
        """Is the quote in its title or its text (``prompts.quoted``)?"""
        return bool(quote) and quoted(quote, f"{self.title}\n{self.text}")


def _cut(paragraph: str, most: int) -> list[str]:
    """A paragraph longer than ``most``, cut at the end of a sentence, else at a space."""
    out = []
    while len(paragraph) > most:
        at = max(paragraph.rfind(s, most // 2, most) for s in (". ", "! ", "? ")) + 1 or paragraph.rfind(" ", 1, most) or most
        at = at if at > 0 else most
        out.append(paragraph[:at].strip())
        paragraph = paragraph[at:].strip()
    return out + [paragraph]


def parts_of(text: str, most: int = PART_CHARS) -> list[str]:
    """The whole text, in parts of at most ``most`` characters, split between paragraphs; one part when it is short."""
    text = (text or "").strip()
    if len(text) <= most:
        return [text]
    out: list[str] = []
    for paragraph in (x for p in text.split("\n") if p.strip() for x in _cut(p.strip(), most)):
        if out and len(out[-1]) + 1 + len(paragraph) <= most:
            out[-1] += "\n" + paragraph
        else:
            out.append(paragraph)
    return out


def _part(d: Document, k: int) -> str:
    return parts_of(d.text)[k]


def passages_of(documents: Iterable[Document], make: Callable = Passage, **more) -> list:
    """The passages of some documents, in their order; ``more``: the stage's own fields."""
    out = []
    for d in documents:
        n = 1 if d.chars is not None and d.chars <= PART_CHARS else len(parts_of(d.text))
        out += [make(d.doc_id, d.date, d.source, d.role, d.title, partial(_part, d, k), part=k + 1, parts=n, **more) for k in range(n)]
    return out


def best_of_each(passages: Iterable, rank: Callable, key: Callable = lambda p: p.doc_id) -> list:
    """Of the passages with the same ``key`` (the parts of one document) the first with the highest ``rank``."""
    best: dict = {}
    for p in passages:
        k = key(p)
        if k not in best or rank(p) > rank(best[k]):
            best[k] = p
    return list(best.values())


def to_read(p: Passage) -> bool:
    """It has a row of its own in judge.jsonl. An annotation always, with its text: it is no document that could be looked up."""
    return p.answer is not None and (p.answer.grade >= TO_READ or p.source == "annotation")


def below(passages: Iterable[Passage]) -> dict[str, list[str]]:
    """grade (or ``failed``) -> the places of the passages that are not ``to_read``."""
    out: dict[str, list[str]] = {}
    for p in passages:
        if not to_read(p):
            out.setdefault("failed" if p.answer is None else str(p.answer.grade), []).append(p.place)
    return dict(sorted(out.items(), reverse=True))


def at_place(place: str, text_of: Callable[[str], str]) -> tuple[str, str]:
    """(the id of the document, the text of the passage) of a ``Passage.place``; ``text_of(doc_id)``: a whole text."""
    m = _PLACE.match(place)
    doc_id, k, n = (m[1], int(m[2]), int(m[3])) if m else (place, 1, 1)
    parts = parts_of(text_of(doc_id))
    return doc_id, parts[k - 1] if len(parts) == n else ""


def doc_of(place: str) -> str:
    """The id of the document of a ``Passage.place``."""
    m = _PLACE.match(place)
    return m[1] if m else place


def judged_documents(said: Iterable[dict], gold: Collection[str] = ()) -> list[str]:
    """The ids of the documents that were judged, of parts of a row of judge.jsonl (``said``: each with ``passages`` and ``others``; of stage
    relevance one per target). One with a failed call is not among them, unless it is ``gold``: it may be relevant, and nobody knows."""
    read, failed = {}, set()
    for part in said:
        read |= dict.fromkeys(doc_of(p["place"]) for p in part.get("passages", ()))
        for grade, places in part.get("others", {}).items():
            if grade == "failed":
                failed |= set(map(doc_of, places))
            else:
                read |= dict.fromkeys(map(doc_of, places))
    return [i for i in read if i not in failed or i in gold]
