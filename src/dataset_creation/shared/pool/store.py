"""The files that hold the articles of the cases, and the text of a document in them.

The pool, which stage articles leaves in data_build/2_articles/ (written by stages/articles/build.py):
    pool.jsonl        one row per document: the cases' own, every usable article of the days before their T0, and the
                      articles chosen for them after the outcome
    index.jsonl       per document of it: its place in pool.jsonl, its day, its group of copies, its title
    selected.jsonl    per case, the days of its corpus and the articles chosen after its outcome
    manifest.json     counts, settings, days, the pool's ``version`` and that of each dataset's part
    coverage.jsonl    one row per case of every dataset: {case_id, dataset, coverage}
    sample.jsonl      cases to read by hand, of every dataset

What stage reference found for its judge, before there is a pool: data_build/1_reference/<dataset>/search/<month>.jsonl, rows
of the same form (external/news_search.py).

``Texts`` reads single documents of either, by their place, so a run reads only the articles it needs.
"""

import json
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from dataset_creation.pipeline.paths import POOL_MANIFEST, POOL_ROOT, DatasetPaths
from utils.io import iter_jsonl, read_json

POOL_FILE = POOL_ROOT / "pool.jsonl"
INDEX_FILE = POOL_ROOT / "index.jsonl"
SELECTED_FILE = POOL_ROOT / "selected.jsonl"
MANIFEST_FILE = POOL_MANIFEST
COVERAGE_FILE = POOL_ROOT / "coverage.jsonl"
SAMPLE_FILE = POOL_ROOT / "sample.jsonl"
NEWS = "forecast_news"   # ``part`` of an article; that of a dataset's document is the dataset


def manifest() -> dict | None:
    """The pool's manifest; None when it is not built."""
    return read_json(MANIFEST_FILE) if MANIFEST_FILE.is_file() else None


def selected_for(prefix: str = "") -> dict[str, dict]:
    """case_id -> its row of selected.jsonl for the cases whose id starts with ``prefix``."""
    if not SELECTED_FILE.is_file():
        return {}
    return {r["case_id"]: r for r in iter_jsonl(SELECTED_FILE) if r["case_id"].startswith(prefix)}


@dataclass(slots=True)
class Entry:
    """Where a document is, and what is known of it without reading it."""

    path: Path
    offset: int
    length: int
    date: str | None
    title: str
    part: str = NEWS
    group: str = ""   # the same for the copies of one article: the id of one of them


def index_row(row: dict, offset: int, length: int, group: str) -> list:
    """A row of index.jsonl; the day comes second, so that a reader can tell without parsing the line (``read_index``)."""
    return [row["id"], row["date"], offset, length, row["part"], group, row["title"] or ""]


def read_index(ids: Collection[str] = (), days: Collection[str] = ()) -> dict[str, Entry]:
    """id -> its ``Entry``, of the documents of ``ids`` and of every one of ``days``."""
    if not ids and not days:
        return {}
    if not INDEX_FILE.is_file():
        raise FileNotFoundError(f"{INDEX_FILE} missing: run stage 'articles' first")
    out = {}
    with open(INDEX_FILE, encoding="utf-8") as f:
        for line in f:
            i, day, offset, length, part, group, title = json.loads(line)
            if i in ids or day in days:
                out[i] = Entry(POOL_FILE, offset, length, day, title, part, group)
    return out


def pool_index(ids: Collection[str]) -> dict[str, Entry]:
    """id -> its ``Entry``, for the documents of ``ids`` the pool holds."""
    return read_index(ids=set(ids))


class Texts:
    """The text of a document of an index, read from its place in its file."""

    def __init__(self, index: dict[str, Entry]):
        self.index, self.files = index, {}

    def __call__(self, doc_id: str) -> str:
        return self.row(doc_id).get("content") or "" if doc_id in self.index else ""

    def row(self, doc_id: str) -> dict:
        """The whole row of a document of the index."""
        e = self.index[doc_id]
        if e.path not in self.files:
            self.files[e.path] = open(e.path, "rb")
        self.files[e.path].seek(e.offset)
        return json.loads(self.files[e.path].read(e.length))

    def close(self) -> None:
        for f in self.files.values():
            f.close()
        self.files = {}


# ── what stage reference found for its judge ─────────────────────────────────
def search_dir(dataset: str) -> Path:
    return DatasetPaths(dataset).stage_dir("reference") / "search"


def own_documents_file(dataset: str) -> Path:
    """A dataset's own documents (stage questions)."""
    return DatasetPaths(dataset).docs_file("questions")


def search_files(dataset: str) -> list[Path]:
    return sorted(search_dir(dataset).glob("*.jsonl"))


def rows_with_place(files: Iterable[Path]) -> Iterator[tuple[dict, Entry]]:
    """Every row of files of articles, with its ``Entry``."""
    for path in files:
        offset = 0
        with open(path, "rb") as f:
            for raw in f:
                row = json.loads(raw)
                yield row, Entry(path, offset, len(raw), row["date"], row["title"] or "", row["part"], row["id"])
                offset += len(raw)


@dataclass
class Articles:
    """Articles chosen by topic: ``of`` case_id -> [[doc_id, day, score], ...], and where they are."""

    of: dict[str, list[list]] = field(default_factory=dict)
    index: dict[str, Entry] = field(default_factory=dict)
