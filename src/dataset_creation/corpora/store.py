"""The merged corpus: one store for the documents of every dataset and external corpus. NOT IMPLEMENTED.

Built in parts under ``paths.MERGED_CORPUS/<part>/``; a part is a dataset or an
external corpus, and is added or replaced without touching the others. Document ids
are ``<part>/<local id>``. Storage format and index are decided with stage corpus.

What the stages need from it:
    corpus      add_part, stats
    reference   search(before=T1), get
    causes      search(after=T0), get
    relevance   search(before=T0 - buffer), get
"""

from typing import Iterable

from dataset_creation.schema import Doc


class CorpusStore:
    def parts(self) -> list[str]:
        """The parts already built."""
        raise NotImplementedError

    def add_part(self, name: str, docs: Iterable[Doc]) -> dict:
        """Write or replace one part; returns its counts (documents, dated, date range)."""
        raise NotImplementedError

    def get(self, doc_id: str) -> Doc:
        raise NotImplementedError

    def search(self, query: str, *, before: str | None = None, after: str | None = None,
               k: int = 100, retriever: str = "bm25") -> list[tuple[str, float]]:
        """(doc_id, score), best first. ``before`` / ``after`` bound the availability
        date (exclusive); a bound excludes undated documents."""
        raise NotImplementedError

    def stats(self) -> dict:
        """Per part: documents, dated share, date range, duplicates linked."""
        raise NotImplementedError
