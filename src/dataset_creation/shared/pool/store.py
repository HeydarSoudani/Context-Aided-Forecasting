"""The files of the merged pool, which stage articles leaves in data_build/1_articles/, and the text of its documents.

    pool.jsonl        the merged pool, one row per document                       (stages/articles/build.py)
    selected.jsonl    per case, the forecast-news documents selected for it       (stages/articles/build.py)
    manifest.json     counts, inputs, days, the pool's ``version`` and that of each dataset's part (stages/articles/build.py)
    coverage.jsonl    one row per case of every dataset: {case_id, dataset, coverage}
    sample.jsonl      cases to read by hand, of every dataset

``pool_index`` and ``Texts`` read single documents: through an index made once per pool version
(data_build/1_articles/index/<version>.jsonl: per document its place in pool.jsonl, its
expectation words and its title), so a run reads only the articles it needs.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from dataset_creation.pipeline.paths import POOL_MANIFEST, POOL_ROOT, DatasetPaths
from dataset_creation.shared.text import cue_count
from utils import console
from utils.io import iter_jsonl, read_json, write_jsonl

POOL_FILE = POOL_ROOT / "pool.jsonl"
SELECTED_FILE = POOL_ROOT / "selected.jsonl"
MANIFEST_FILE = POOL_MANIFEST
COVERAGE_FILE = POOL_ROOT / "coverage.jsonl"
SAMPLE_FILE = POOL_ROOT / "sample.jsonl"


def manifest() -> dict | None:
    """The pool's manifest; None when it is not built."""
    return read_json(MANIFEST_FILE) if MANIFEST_FILE.is_file() else None


def version() -> str:
    """The version of the pool; an error when it is not built."""
    found = (manifest() or {}).get("version")
    if not found or not POOL_FILE.is_file():
        raise FileNotFoundError(f"{POOL_FILE} or its manifest missing: run stage 'articles' first")
    return found


def selected_for(prefix: str = "") -> dict[str, dict]:
    """case_id -> its row of selected.jsonl ({docs, top}) for the cases whose id starts with ``prefix``."""
    if not SELECTED_FILE.is_file():
        return {}
    return {r["case_id"]: r for r in iter_jsonl(SELECTED_FILE) if r["case_id"].startswith(prefix)}


def part_version(dataset: str) -> str | None:
    """The version of a dataset's part of the pool (``ids_of``); None when the pool was built without it."""
    return ((manifest() or {}).get("datasets") or {}).get(dataset, {}).get("version")


def ids_of(dataset: str) -> set[str]:
    """A dataset's part of the pool: its own documents and those its cases selected."""
    own = {row["doc_id"] for row in iter_jsonl(DatasetPaths(dataset).docs_file("questions"))}
    return own | {d[0] for row in selected_for(f"{dataset}/").values() for d in row["docs"]}


INDEX_DIR = POOL_ROOT / "index"   # the index of pool.jsonl, one file per pool version

@dataclass
class Entry:
    """A document of pool.jsonl in the index: where its row is, its expectation words, its title."""

    offset: int
    length: int
    cues: int
    title: str


def _build_index(path: Path) -> None:
    """One pass over pool.jsonl: [id, offset, length, expectation words, title] per document."""
    bar = console.step_bar(max(1, POOL_FILE.stat().st_size // 2 ** 20), "index of the pool (once per pool version)", unit="MB")

    def rows():
        offset = done_mb = 0
        with open(POOL_FILE, "rb") as f:
            for raw in f:
                row = json.loads(raw)
                title, content = row.get("title") or "", row.get("content") or ""
                yield [row["id"], offset, len(raw), cue_count(f"{title}\n{content}"), title]
                offset += len(raw)
                if offset // 2 ** 20 > done_mb:
                    bar.update(offset // 2 ** 20 - done_mb)
                    done_mb = offset // 2 ** 20
    try:
        write_jsonl(path, rows())
    finally:
        bar.close()


def _index_file() -> Path:
    path = INDEX_DIR / f"{version()}.jsonl"
    if not path.is_file():
        _build_index(path)
        for old in set(INDEX_DIR.glob("*.jsonl")) - {path}:   # of a pool that is no more
            old.unlink(missing_ok=True)
    return path


def pool_index(ids: set[str]) -> dict[str, Entry]:
    """id -> its ``Entry``, for the documents of ``ids`` the pool holds."""
    if not ids:
        return {}
    out = {}
    with open(_index_file(), encoding="utf-8") as f:
        for line in f:   # a row starts with ["<id>", : parsed only when wanted
            if line[2:line.find('"', 2)] in ids:
                i, offset, length, cues, title = json.loads(line)
                out[i] = Entry(offset, length, cues, title)
    return out


class Texts:
    """The text of a document of the index, read from its place in pool.jsonl."""

    def __init__(self, index: dict[str, Entry]):
        self.index, self.file = index, None

    def __call__(self, doc_id: str) -> str:
        return self.row(doc_id).get("content") or "" if doc_id in self.index else ""

    def row(self, doc_id: str) -> dict:
        """The whole row of a document of the index."""
        e = self.index[doc_id]
        if self.file is None:
            self.file = open(POOL_FILE, "rb")
        self.file.seek(e.offset)
        return json.loads(self.file.read(e.length))

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
