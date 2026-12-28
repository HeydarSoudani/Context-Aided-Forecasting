"""BM25, as stage corpus selects the articles of a case with it (stages/corpus/select.py): ``scored_text``, what is
scored of a document, and ``build``, the index of some texts, made in memory.
"""

import logging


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
