"""Which articles of a case an LLM judges. The stages reference, causes and relevance choose them in the same way, each with a query of its own:

    search = open_search(ctx)
    documents = pool.documents(case, first, last)                            # by date, copies once (shared/pool/documents.py)
    documents = search.select(case, documents, query, first, last)           # of these the ones to judge
    search.save()

With ``--search-space-reduction yes`` they are the case's own documents, all of them, and the ``--top-k`` best articles for the query (BM25).
With ``no``, and for a dataset without news (Dr-CiK), ``select`` returns every document. The days and the copies are settled before the
search: it only takes articles away. A hit that is a copy stands for the one that was kept; one that is a copy of an own
document is judged as that, and does not count.

What was chosen is kept in search.jsonl of the stage's folder, a row per query: the ids with their scores, best first. A later run takes it from
there as long as the case has as many articles as then, also when days were added to the index, which changes the scores a little: the LLM's
answers on the done cases stay in use. It searches again for a larger ``--top-k``; for a smaller one it takes the first of the row, which
stays whole.
"""

from collections.abc import Callable
from functools import partial
from pathlib import Path

from dataset_creation.schema import Case
from dataset_creation.shared.pool.documents import Document
from dataset_creation.shared.search_space import news_index
from dataset_creation.windows import days_between
from retriever import create_retriever
from retriever.bm25 import K1, B
from utils.io import iter_jsonl, write_jsonl

METHOD = "bm25"   # of retriever.RETRIEVERS
MORE = 200   # asked beyond k at first: hits that are copies do not count


class Search:
    def __init__(self, on: bool, top_k: int, file: Path, k1: float = K1, b: float = B, folder: Path = news_index.ROOT,
                 searcher: Callable = partial(create_retriever, METHOD)):
        self.on, self.top_k, self.file, self.folder = on, top_k, file, folder
        self.options = {"k1": k1, "b": b}
        self._open, self._searcher = searcher, None
        self._kept = {self._key(r): r for r in iter_jsonl(file)} if on and file.is_file() else {}
        self._used: dict[tuple, dict] = {}
        self._days: tuple[dict, dict] | None = None
        self.counts = {"searches": 0, "kept_from_before": 0, "articles": 0, "articles_chosen": 0}

    @staticmethod
    def _key(row: dict) -> tuple:
        return row["case_id"], row["query"], row["first"], row["last"]

    def not_indexed(self, first: str, last: str) -> list[str]:
        """The stored days from ``first`` to ``last`` that are not in the index as they are now."""
        if not self.on:
            return []
        if self._days is None:
            self._days = news_index.stored_days(), news_index.indexed_days(self.folder)
        stored, indexed = self._days
        return [d for d in days_between(first, last) if d in stored and indexed.get(d) != stored[d]]

    def at_most(self, articles: int) -> int:
        """How many of so many articles would be chosen."""
        return min(self.top_k, articles) if self.on else articles

    def select(self, case: Case, documents: list[Document], query: str, first: str, last: str) -> list[Document]:
        articles = {d.doc_id: d for d in documents if d.source != "own"}
        if not self.on or len(articles) <= self.top_k:
            return documents
        row = {"case_id": case.case_id, "query": " ".join(query.split()), "first": first, "last": last, "top_k": self.top_k, **self.options,
               "articles": len(articles)}
        before = self._kept.get(self._key(row))
        if before and self._holds(before, row, articles):
            found = dict(list(zip(before["docs"], before["scores"]))[:self.top_k])
            self.counts["kept_from_before"] += 1
            row = before
        else:
            missing = self.not_indexed(first, last)
            if missing:
                raise RuntimeError(f"{case.case_id}: {len(missing)} days of its articles are not in the search index ({missing[0]} ..): run {news_index.HOW}")
            found = self._find(row["query"], documents, articles, first, last)
            self.counts["searches"] += 1
            row |= {"docs": list(found), "scores": list(found.values())}
        self._used[self._key(row)] = row
        self.counts["articles"] += len(articles)
        self.counts["articles_chosen"] += len(found)
        return [d for d in documents if d.source == "own" or d.doc_id in found]

    def _holds(self, before: dict, row: dict, articles: dict) -> bool:
        """Is what an earlier run chose still right? It had as many articles, asked for as many or got all there were."""
        enough = before["top_k"] >= row["top_k"] or len(before["docs"]) < before["top_k"]
        return enough and all(before[k] == row[k] for k in ("articles", *self.options)) and all(i in articles for i in before["docs"])

    def _find(self, query: str, documents: list[Document], articles: dict[str, Document], first: str, last: str) -> dict[str, float]:
        """doc_id -> score of the ``top_k`` best articles, best first."""
        if self._searcher is None:
            self._searcher = self._open(self.folder, **self.options)
        stands_for = {c.doc_id: d.doc_id for d in documents for c in d.copies} | {i: i for i in articles}
        days, n = days_between(first, last), self.top_k + MORE
        while True:
            hits = self._searcher.search(query, days, n)
            found: dict[str, float] = {}
            for doc_id, score in hits:
                kept = stands_for.get(doc_id)
                if kept in articles and len(found) < self.top_k:
                    found.setdefault(kept, round(score, 4))
            if len(found) == self.top_k or len(hits) < n:
                return found
            n *= 2

    def save(self) -> None:
        """search.jsonl: the searches of this run, and of the cases it did not work on those of earlier runs."""
        if self._used:
            worked_on = {case_id for case_id, *_ in self._used}
            write_jsonl(self.file, [*(r for k, r in self._kept.items() if k[0] not in worked_on), *self._used.values()])

    def report(self) -> dict:
        """What the step's counts say of it."""
        if not self.on:
            return {"method": "none: every article of the days"}
        return {"method": METHOD, "top_k": self.top_k, **self.options, **self.counts}


def open_search(ctx) -> Search:
    """The search of a stage's run (``ctx``: pipeline.context.StageContext). Nothing is opened before the first query."""
    cfg = ctx.cfg.get("search") or {}
    on = bool(cfg.get("use")) and bool(ctx.cfg["news"].get("use", True))
    return Search(on, int(cfg.get("top_k", 0)), ctx.paths.stage_dir(ctx.stage) / "search.jsonl" if on else Path(),
                  **{key: float(cfg[key]) for key in ("k1", "b") if key in cfg})
