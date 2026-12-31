"""The usable articles of forecast-news on disk, one pair of files per day, shared by every stage and dataset:

    data_build/forecast_news/<YYYY-MM>/<day>.jsonl         the articles, one row each: id, title, content, date (the day it
                                                           was available: ``schema.Doc.available``), url, part, available_by_design
    data_build/forecast_news/<YYYY-MM>/<day>.index.jsonl   first what the day was read with (``settings``), the counts and a
                                                           ``hash`` of its articles; then per article its place, length, title and
                                                           keys (utils/copies.py). It is written last: with it the day is stored

external/news.py says which articles are usable and fills the days; stages reference and articles ask for the days their cases need.
Which of them a case reads is decided by its days only (shared/pool/documents.py). A day never changes with the cases.

A text is read from its place when it is asked for (``read_row``), so a run holds the articles of a case without their texts.
"""

import hashlib
import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

from dataset_creation.pipeline.paths import POOL_MANIFEST, POOL_ROOT, DatasetPaths
from dataset_creation.shared.text import title_key
from utils.copies import text_key, url_key
from utils.io import read_json, replacing
from utils.paths import BUILD_ROOT

NEWS_ROOT = BUILD_ROOT / "forecast_news"
MANIFEST_FILE = POOL_MANIFEST              # what stage articles built (stages/articles/build.py)
COVERAGE_FILE = POOL_ROOT / "coverage.jsonl"
SAMPLE_FILE = POOL_ROOT / "sample.jsonl"
FORMAT = 1   # of the files of a day; another one: read again


def manifest() -> dict | None:
    """What stage articles built; None when it has not run."""
    return read_json(MANIFEST_FILE) if MANIFEST_FILE.is_file() else None


def text_file(day: str) -> Path:
    return NEWS_ROOT / day[:7] / f"{day}.jsonl"


def index_file(day: str) -> Path:
    return NEWS_ROOT / day[:7] / f"{day}.index.jsonl"


@dataclass(slots=True)
class Entry:
    """An article without its text, and where that is."""

    doc_id: str
    date: str
    path: Path
    offset: int
    length: int
    chars: int                 # of its text
    title: str
    title_key: str
    keys: tuple[str, ...]      # two documents with a key in common are copies


def keys(url: str, text: str) -> tuple[str, ...]:
    return tuple(k for k in (url_key(url), text_key(text)) if k)


def write_day(day: str, rows: list[dict], counts: dict, settings: dict) -> None:
    index_file(day).unlink(missing_ok=True)   # the two belong together
    places, offset, h = [], 0, hashlib.sha1()
    with replacing(text_file(day)) as tmp, open(tmp, "wb") as f:
        for row in sorted(rows, key=lambda r: r["id"]):
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            f.write(line)
            h.update(line)
            places.append([row["id"], row["date"], offset, len(line), len(row["content"].strip()), row["title"] or "", keys(row["url"], row["content"])])
            offset += len(line)
    head = {"format": FORMAT, "settings": settings, "counts": counts, "hash": h.hexdigest()[:16]}
    with replacing(index_file(day)) as tmp, open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in (head, *places))


def head_of(day: str) -> dict | None:
    """What a day was stored with; None when it is not stored."""
    if not index_file(day).is_file():
        return None
    with open(index_file(day), encoding="utf-8") as f:
        return json.loads(f.readline())


def stored(day: str, settings: dict) -> bool:
    head = head_of(day)
    return head is not None and (head["format"], head["settings"]) == (FORMAT, settings)


def read_day(day: str) -> list[Entry]:
    """The articles of a day, by id; none when it is not stored."""
    if not index_file(day).is_file():
        return []
    path = text_file(day)
    with open(index_file(day), encoding="utf-8") as f:
        next(f)
        return [Entry(i, date, path, offset, length, chars, title, title_key(title, i), tuple(k))
                for i, date, offset, length, chars, title, k in map(json.loads, f)]


def read_row(entry: Entry) -> dict:
    """The whole row of an article. The file is opened each time: the calls of an LLM read many at once."""
    with open(entry.path, "rb") as f:
        f.seek(entry.offset)
        return json.loads(f.read(entry.length))


def find(ids: Collection[str], days: Iterable[str] | None = None) -> dict[str, Entry]:
    """id -> its ``Entry``, for the articles of ``ids`` that are stored (``days``: only looked for on these)."""
    left, out = set(ids), {}
    if days is None:
        days = sorted(p.name.removesuffix(".index.jsonl") for p in NEWS_ROOT.glob("*/*.index.jsonl")) if left else ()
    for day in days:
        if not left:
            break
        for e in read_day(day):
            if e.doc_id in left:
                out[e.doc_id] = e
                left.discard(e.doc_id)
    return out


# ── for a dataset, which knows no paths of the pipeline ──────────────────────
def own_documents_file(dataset: str) -> Path:
    """A dataset's own documents (stage questions)."""
    return DatasetPaths(dataset).docs_file("questions")


def reference_dir(dataset: str) -> Path:
    return DatasetPaths(dataset).stage_dir("reference")
