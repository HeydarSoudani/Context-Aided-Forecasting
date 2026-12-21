"""Looking documents up by URL in our forecast-news download: no network, so it runs first.

``scan`` reads the URL column of each day's files and calls back for every article whose URL
(without tracking parameters, see ``corpora/keys.py``) is wanted. ``Memo`` remembers which
documents were looked up against which days, so a rerun scans only when either changed.
"""

import json
from pathlib import Path
from typing import Callable

from dataset_creation.corpora import forecast_news
from dataset_creation.corpora.keys import url_key
from dataset_creation.pipeline import console
from dataset_creation.recovery import web


def keys_of(url: str) -> set[str]:
    """The keys a document's URL can be found under (as given, and without its query string)."""
    return {url_key(v) for v in web.url_variants(web.original_url(url)[0])} - {None}


def scan(wanted: dict[str, dict[str, list]], on_match: Callable, label: str, note: Callable[[], str],
         columns: list[str] | None = None) -> None:
    """``wanted``: day -> URL key -> the items that want it. ``on_match(item, row, day)`` gets the
    article's ``columns`` (default ``url``, ``title`` and ``content``; ``url`` is always read)."""
    import pyarrow.parquet as pq

    columns = list(dict.fromkeys(["url", *(columns or ["title", "content"])]))

    bar = console.step_bar(len(wanted), f"{label}: days", unit="day")
    for day in sorted(wanted):
        keys = wanted[day]
        for path in sorted(forecast_news.day_dir(day).glob("articles_b*.parquet")):
            urls = pq.read_table(path, columns=["url"]).column("url").to_pylist()
            rows = [i for i, u in enumerate(urls) if u and url_key(u) in keys]
            if not rows:
                continue
            for row in pq.read_table(path, columns=columns).take(rows).to_pylist():
                for item in keys[url_key(row["url"])]:
                    on_match(item, row, day)
        bar.note = note()
        bar.update()
    bar.close()


class Memo:
    """Which ids were looked up, and against which days (``signature``)."""

    def __init__(self, path: Path, field: str):
        self.path, self.field = path, field

    def seen(self, signature: str) -> set[str]:
        memo = json.loads(self.path.read_text()) if self.path.is_file() else {}
        return set(memo.get(self.field, [])) if memo.get("days") == signature else set()

    def save(self, signature: str, ids: set[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"days": signature, self.field: sorted(ids)}))
