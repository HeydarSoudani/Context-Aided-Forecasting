"""BM25: over the merged corpus (``Search``), and the parts stage corpus selects its articles with
(stages/corpus/select.py): ``scored_text``, what is scored of a document, and ``build``.

    search = Search(part="reform", score_words=400)
    search.top(query, k, start, end)        # [(doc id, date, score)] of the documents dated in the window, best first

A dataset is searched in its own documents and the forecast-news articles, never in another dataset's, and
only in documents with a date. The index holds all of them, whatever window is asked for: the weight of a word
depends on the documents indexed, so the same query and window give the same documents in every run, also
once more cases are done. It is made once per corpus version, in data_build/1_corpus/search_index/, and holds
no text: read that with ``merged.Texts``.
"""

import logging
import os
import shutil
from pathlib import Path

from dataset_creation.corpora import merged
from utils import console
from utils.io import iter_jsonl, read_json, write_json

INDEX_DIR = merged.MERGED_CORPUS / "search_index"
SHARED_PART = "forecast_news"


def scored_text(title: str | None, text: str | None, words: int) -> str:
    """What BM25 scores of a document: its title and the first ``words`` words of its text."""
    return f"{title or ''}\n{' '.join((text or '').split()[:words])}"


def new_tokenizer():
    import bm25s
    import Stemmer

    logging.getLogger("bm25s").setLevel(logging.WARNING)
    return bm25s.tokenization.Tokenizer(stemmer=Stemmer.Stemmer("english"), stopwords="en")


def build(texts: list[str]) -> tuple:
    """(tokenizer, BM25 index) of the texts."""
    import bm25s

    tokenizer, bm25 = new_tokenizer(), bm25s.BM25()
    bm25.index(tokenizer.tokenize(texts, update_vocab=True, return_as="ids", show_progress=False), show_progress=False)
    return tokenizer, bm25


def _make(folder: Path, part: str, score_words: int) -> None:
    """The index of one dataset. Written beside its place and then moved there: a run that is stopped leaves
    no half of one."""
    console.detail(f"search index of {part} (once per corpus version) ...")
    ids, dates, texts = [], [], []
    for r in iter_jsonl(merged.CORPUS_FILE):
        if r["part"] in (part, SHARED_PART) and r["date"]:
            ids.append(r["id"])
            dates.append(r["date"])
            texts.append(scored_text(r["title"], r["content"], score_words))
    if not texts:
        raise RuntimeError(f"{merged.CORPUS_FILE} has no dated document for {part}")
    tokenizer, bm25 = build(texts)
    tmp = folder.with_name(f"{folder.name}.tmp{os.getpid()}")
    tmp.mkdir(parents=True)
    try:
        bm25.save(str(tmp), show_progress=False)
        tokenizer.save_vocab(str(tmp))
        write_json(tmp / "documents.json", {"ids": ids, "dates": dates})
        if not folder.exists():   # else another run was faster
            tmp.rename(folder)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Search:
    def __init__(self, part: str, score_words: int):
        import bm25s
        import numpy as np

        folder = INDEX_DIR / f"{merged.version()}_{score_words}" / part
        if not folder.is_dir():
            _make(folder, part, score_words)
        documents = read_json(folder / "documents.json")
        self.ids, self.dates = documents["ids"], np.array(documents["dates"])
        self._tokenizer = new_tokenizer()
        self._tokenizer.load_vocab(str(folder))
        self._bm25 = bm25s.BM25.load(str(folder), load_vocab=True, show_progress=False)

    def __len__(self) -> int:
        return len(self.ids)

    def top(self, query: str, k: int, start: str, end: str) -> list[tuple[str, str, float]]:
        """The ``k`` best documents dated from ``start`` to ``end``; only those that share a word with the query."""
        inside = (self.dates >= start) & (self.dates <= end)
        if not inside.any():
            return []
        tokens = self._tokenizer.tokenize([query], update_vocab=False, return_as="ids", show_progress=False)
        found, scores = self._bm25.retrieve(tokens, k=min(k, int(inside.sum())), show_progress=False,
                                            weight_mask=inside.astype("float32"))
        return [(self.ids[i], str(self.dates[i]), round(float(s), 3)) for i, s in zip(found[0], scores[0]) if s > 0]
