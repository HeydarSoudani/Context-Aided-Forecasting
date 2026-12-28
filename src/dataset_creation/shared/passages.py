"""A passage: a document of a case as a passage judge reads it, and what came of it. One record for the stages
reference, causes and relevance; each adds its own fields (reference: judge.py, causes: contract.py,
relevance: ``Pair`` of work.py).
"""

from dataclasses import dataclass

from dataset_creation.shared.pool.documents import Document
from dataset_creation.pipeline.prompts import quoted


@dataclass
class Passage:
    doc_id: str
    date: str | None
    source: str                    # own (the dataset's document of the case) | corpus (forecast-news) | annotation (the dataset's evidence statements)
    role: str                      # the dataset's role (own documents)
    title: str
    text: str                      # what the judge reads: the whole document when it is short, else an excerpt
    answer: object = None          # the ``Answer`` of the step; None: not asked, or the call failed
    used: str = ""                 # what came of it: the step's own words

    @classmethod
    def of(cls, d: Document, text: str, **more) -> "Passage":
        """The document with the ``text`` to read of it; ``more``: the stage's own fields."""
        return cls(d.doc_id, d.date, d.source, d.role, d.title, text, **more)

    @property
    def shown_title(self) -> str:
        return self.title or "(no title)"

    def has(self, quote: str | None) -> bool:
        """Is the quote in its title or its text (``prompts.quoted``)?"""
        return quoted(quote, f"{self.title}\n{self.text}")
