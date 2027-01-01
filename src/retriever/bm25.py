"""``BM25Retriever``, as in DRA_Uncertainty, with a filter on the day: it takes documents out and changes no score."""

from collections.abc import Collection
from pathlib import Path

from . import java
from .base import BaseRetriever
from .indexing import bm25_index

K1, B = 0.9, 0.4   # the defaults of Pyserini


class BM25Retriever(BaseRetriever):
    name = "bm25"

    def __init__(self, folder: Path, k1: float = K1, b: float = B):
        java_class = java.classes()
        from jnius import cast
        self._query = lambda q: cast("org.apache.lucene.search.Query", q)   # ``search`` has several forms: this one takes a query
        self._make, self._term, self._term_query = (java_class(f"{package}.{name}") for package, name in (
            ("io.anserini.search.query", "QueryGeneratorUtils"), ("org.apache.lucene.index", "Term"), ("org.apache.lucene.search", "TermQuery")))
        self._words = java_class("io.anserini.search.query.BagOfWordsQueryGenerator")()
        self.searcher = java_class("io.anserini.search.SimpleSearcher")(str(bm25_index.lucene(folder)))
        self.searcher.set_bm25(float(k1), float(b))

    def _search(self, query: str, days: Collection[str], k: int) -> list[tuple[str, float]]:
        of_days = self._make.getBooleanQueryBuilder()
        for day in days:
            of_days.add(self._term_query(self._term("day", bm25_index.day_term(day))), self._make.getBooleanClauseShould())
        both = self._make.getBooleanQueryBuilder()
        both.add(self._words.buildQuery("contents", self.searcher.get_analyzer(), query), self._make.getBooleanClauseMust())
        both.add(of_days.build(), self._make.getBooleanClauseFilter())
        return [(hit.docid, float(hit.score)) for hit in self.searcher.search(self._query(both.build()), k)]

    def cleanup(self) -> None:
        self.searcher.close()
