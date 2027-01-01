"""``create_retriever``: a retriever by its name. Its module is imported only then, so one does not need what another one does."""

from pathlib import Path

from .base import BaseRetriever

RETRIEVERS = ("bm25",)


def create_retriever(name: str, folder: Path, **options) -> BaseRetriever:
    """The retriever ``name`` on the index in ``folder`` (built by indexing/). ``options``: its own, for bm25 ``k1`` and ``b``."""
    if name == "bm25":
        from .bm25 import BM25Retriever
        return BM25Retriever(folder, **options)
    raise ValueError(f"retriever {name!r} ({' | '.join(RETRIEVERS)})")
