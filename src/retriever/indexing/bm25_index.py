"""A BM25 index (Lucene, through Anserini) of documents that have a day, in a folder:

    lucene/         the index: of each document its text (``contents``) and its day (``day``), which a search is limited to. The text is
                    not stored in it again
    manifest.json   the days in it, each with the version of its documents, and how many documents

``update`` adds the days of a ``Source`` that are not in it yet, a month at a time, so a run that was stopped goes on with the month it was
in. A day whose documents have changed since cannot be replaced: then the index is built again, as when it does not have the documents its
manifest says (a folder that was deleted in part). ``write`` is ``build_bm25_index`` of
DRA_Uncertainty, by the class of Anserini that can add to an index (its IndexCollection takes ``-append`` and starts over), and
without what only other uses need: word positions, document vectors and the raw texts.

BM25 counts how rare a word is in the whole index, so a score changes a little when days are added.
"""

import json
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby, islice
from pathlib import Path

from utils.io import read_json, write_json

from .. import java

FORMAT = 1       # of what is indexed of a document; another one: built again
THREADS = 4
BATCH = 1000     # documents handed to Java at once


@dataclass(frozen=True)
class Source:
    """Where the documents come from, by day."""

    days: dict[str, str]                       # day -> the version of its documents (a hash): another one means they have changed
    count: Callable[[str], int]                # day -> how many it has
    rows: Callable[[str], Iterable[dict]]      # day -> its documents: {"id", "text", "day"}


def lucene(folder: Path) -> Path:
    return folder / "lucene"


def manifest(folder: Path) -> dict:
    path = folder / "manifest.json"
    return read_json(path) if path.is_file() else {"format": FORMAT, "documents": 0, "days": {}}


def searchable(folder: Path) -> dict[str, str]:
    """The days a search finds, each with the version of its documents. None when the index itself is missing or of another format, whatever
    the manifest says. Starts no Java."""
    m = manifest(folder)
    return m["days"] if m["format"] == FORMAT and (_is_there(folder) or not m["documents"]) else {}


def _save(folder: Path, m: dict) -> None:
    write_json(folder / "manifest.json", m)


def day_term(day: str) -> str:
    """A day as one word of the index: "2026-03-14" would be three."""
    return "d" + day.replace("-", "")


def _record(row: dict) -> dict:
    """A document as Anserini reads it."""
    return {"id": row["id"], "contents": row["text"], "day": day_term(row["day"])}


def _is_there(folder: Path) -> bool:
    return any(lucene(folder).glob("segments_*"))


def size(folder: Path) -> int:
    """How many documents the index has."""
    if not _is_there(folder):
        return 0
    searcher = java.classes()("io.anserini.search.SimpleSearcher")(str(lucene(folder)))
    try:
        return searcher.get_total_num_docs()
    finally:
        searcher.close()


def write(folder: Path, rows: Iterable[dict], append: bool) -> int:
    """Indexes documents; returns how many. They are in the index when this returns, or none of them: Lucene saves at the end."""
    options = ["-collection", "JsonCollection", "-input", "", "-index", str(lucene(folder)), "-fields", "day", "-threads", str(THREADS)]
    indexer, n, left = java.classes()("io.anserini.index.SimpleIndexer")([*options, *(["-append"] if append else [])]), 0, iter(rows)
    while batch := [json.dumps(_record(row), ensure_ascii=False) for row in islice(left, BATCH)]:
        n += indexer.addRawDocuments(batch)
    indexer.close()
    return n


def _expect(folder: Path, n: int) -> None:
    if (found := size(folder)) != n:
        raise RuntimeError(f"{folder}: {found:,} documents in the index, {n:,} expected: delete this folder and build it again")


def remove(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)


def _settle(folder: Path, m: dict) -> bool:
    """Has the index the documents of its manifest? A run that was stopped left the month it was adding in ``adding``: is it in the index?
    False: nobody can say what is in it."""
    adding, found = m.pop("adding", None), size(folder)
    if adding is None:
        return found == m["documents"]
    if found == m["documents"] + adding["documents"] and adding["documents"]:
        m["documents"] = found
        m["days"].update(adding["days"])
    elif found != m["documents"]:
        return False
    _save(folder, m)
    return True


def update(folder: Path, source: Source, say: Callable[[str], None] = lambda text: None) -> dict:
    """Brings the index up to the days of ``source``; returns its manifest."""
    days, m = source.days, manifest(folder)
    changed = [d for d, version in m["days"].items() if d in days and days[d] != version]
    why = "its format is another one" if m["format"] != FORMAT else \
        f"the documents of {len(changed)} days have changed" if changed else "" if _settle(folder, m) else "it does not have the documents its manifest says"
    if why:
        if m["days"]:
            say(f"built again from the start: {why}")
        remove(folder)
        m = manifest(folder)
    todo = sorted(d for d in days if d not in m["days"])
    say(f"{len(days):,} days stored, {len(m['days']):,} in the index, {len(todo):,} to add")
    for month, of_month in groupby(todo, key=lambda d: d[:7]):
        of_month = list(of_month)
        # the month is named first, so that a stopped run can be settled
        n = sum(map(source.count, of_month))
        _save(folder, {**m, "adding": {"documents": n, "days": {d: days[d] for d in of_month}}})
        if n:
            write(folder, (row for d in of_month for row in source.rows(d)), append=m["documents"] > 0)
        _expect(folder, m["documents"] + n)
        m["documents"] += n
        m["days"].update({d: days[d] for d in of_month})
        _save(folder, m)
        say(f"{month}: {len(of_month)} days, {n:,} documents added; {m['documents']:,} in the index")
    return m
