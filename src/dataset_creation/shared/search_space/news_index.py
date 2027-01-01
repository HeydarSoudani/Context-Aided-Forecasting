"""The BM25 index of every stored article (shared/pool/store.py), in data_build/bm25_index/: one for all stages and datasets. What an
index is made of, and how days are added to it: src/retriever/indexing/bm25_index.py. Step index of stage corpus brings it up to date.
"""

from collections.abc import Callable
from pathlib import Path

from dataset_creation.shared.pool import store
from retriever.indexing import bm25_index
from utils.io import iter_jsonl
from utils.paths import BUILD_ROOT

ROOT = BUILD_ROOT / "bm25_index"
HOW = "python experiments/dataset_creation/build_dataset.py --stage corpus --step index"


def row(article: dict) -> dict:
    """An article of the store as the index takes it: its title and its whole text."""
    return {"id": article["id"], "text": f"{article['title'] or ''}\n{article['content']}", "day": article["date"]}


def stored_days() -> dict[str, str]:
    """day -> the hash of its articles, of every day in the store."""
    days = sorted(p.name.removesuffix(".index.jsonl") for p in store.NEWS_ROOT.glob("*/*.index.jsonl"))
    return {day: store.head_of(day)["hash"] for day in days}


def indexed_days(folder: Path = ROOT) -> dict[str, str]:
    """The same of every day in the index."""
    return bm25_index.manifest(folder)["days"]


def to_index(folder: Path = ROOT) -> list[str]:
    """The stored days that are not in the index as they are now."""
    indexed = indexed_days(folder)
    return [day for day, version in stored_days().items() if indexed.get(day) != version]


def update(folder: Path = ROOT, say: Callable[[str], None] = lambda text: None) -> dict:
    """Brings the index up to the stored days; returns its manifest."""
    source = bm25_index.Source(stored_days(), lambda day: len(store.read_day(day)), lambda day: map(row, iter_jsonl(store.text_file(day))))
    return bm25_index.update(folder, source, say)
