"""What earlier runs recovered, in a folder of data_raw/<dataset>/: two append-only files.

    articles.jsonl   the recovered text of a document (the last row of a document wins)
    log.jsonl        one row per attempt: verdict, source, what was tried

Appending makes a run stoppable at any point: the next one reads both and continues.
"""

import threading
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from utils.io import append_jsonl, iter_jsonl


class Store:
    def __init__(self, folder: Path, key: str):
        self.folder, self.key = folder, key   # key: the id field of the rows ("doc_id", "article_id")
        self._lock = threading.Lock()

    def _rows(self, name: str) -> Iterator[dict]:
        path = self.folder / name
        return iter_jsonl(path) if path.is_file() else iter(())

    def articles(self) -> dict[str, dict]:
        """id -> its last articles.jsonl row."""
        return {r[self.key]: r for r in self._rows("articles.jsonl")}

    def last(self) -> dict[str, dict]:
        """id -> its last attempt."""
        return {r[self.key]: r for r in self._rows("log.jsonl")}

    def web_attempts(self, extended: bool = False) -> dict[str, int]:
        """id -> attempts at the web (the forecast-news lookup is not one); with ``extended``,
        only those of retry passes (the extended search)."""
        out: dict[str, int] = defaultdict(int)
        for r in self._rows("log.jsonl"):
            if r.get("source", "web") != "forecast_news" and (r.get("extended") or not extended):
                out[r[self.key]] += 1
        return out

    def record(self, entry: dict, article: dict | None = None) -> None:
        """Append an attempt, and the text it recovered if any. Thread-safe."""
        with self._lock:
            if article is not None:
                append_jsonl(self.folder / "articles.jsonl", article)
            append_jsonl(self.folder / "log.jsonl", entry)
