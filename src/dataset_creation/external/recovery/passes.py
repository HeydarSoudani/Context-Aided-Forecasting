"""One pass over the documents to do (``run_pass``: a thread pool, one bar, a time budget), and what earlier
runs recovered (``Store``): two append-only files in a folder of data_raw/<dataset>/.

    articles.jsonl   the recovered text of a document (the last row of a document wins)
    log.jsonl        one row per attempt: verdict, source, what was tried

Appending makes a run stoppable at any point: the next one reads both and continues.
"""

import os
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterator

from utils import console
from utils import web
from utils.io import append_jsonl, iter_appended


class Budget:
    """The time a step that fetches (step.py) may take, for all datasets together (None = no limit). It is over at once when a service
    the step needs stops answering (``stop``): what is left waits for the next run."""

    def __init__(self, hours: float | None):
        self.hours = hours
        self.deadline = time.monotonic() + 3600 * hours if hours is not None else None
        self.stopped = ""      # why, when it was stopped

    def stop(self, why: str) -> None:
        self.stopped = why

    def over(self) -> bool:
        return bool(self.stopped) or (self.deadline is not None and time.monotonic() > self.deadline)

    def why(self) -> str:
        """Why it is over."""
        return self.stopped or "time budget"

    def left(self) -> float | None:
        """Hours left (None = no limit)."""
        return None if self.deadline is None else max(0.0, round((self.deadline - time.monotonic()) / 3600, 2))


def job_hours_left() -> float | None:
    """Hours until the Slurm job this runs in is stopped; None outside a job (or if Slurm does not say)."""
    end = os.environ.get("SLURM_JOB_END_TIME")
    if end and end.isdigit():
        return max(0.0, (int(end) - time.time()) / 3600)
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:   # "%L": time left, as [days-]hours:minutes:seconds
        left = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True, timeout=30).stdout.strip()
        days, _, clock = left.rpartition("-")
        parts = [int(x) for x in clock.split(":")]
        seconds = sum(x * 60 ** i for i, x in enumerate(reversed(parts)))
        return (int(days or 0) * 86400 + seconds) / 3600
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def run_pass(todo: list, attempt: Callable, *, label: str, workers: int, budget: Budget | None = None,
             setup: Callable | None = None, note: Callable[[list[dict]], str] | None = None) -> tuple[list[dict], int]:
    """Run ``attempt(item, local, status) -> (entry, ok)`` on every item; returns the entries and
    how many items are left for the next run because the budget is over: not started, or given up when a service stopped
    answering (``web.ServiceDown``, which ends the budget). Such an item has no result, so the next run takes it again.

    ``local`` is the worker's own state: ``local.session`` (a requests session) and whatever
    ``setup(local)`` adds. ``status(text)`` shows what the worker is on. ``attempt`` records its
    own result (so a stopped run loses nothing). ``note(entries)`` is shown on the bar.

    An error in ``attempt`` (or Ctrl-C) stops the pass: the items not started are dropped and the
    error is raised once the running ones are done."""
    import requests

    if not todo:
        return [], 0
    budget = budget or Budget(None)
    local, lock, slots = threading.local(), threading.Lock(), iter(range(workers))
    bars = console.worker_bars(len(todo), label, workers)
    entries: list[dict] = []

    def work(item):
        if budget.over():
            return None
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.headers["User-Agent"] = web.USER_AGENT
            if setup:
                setup(local)
            with lock:
                local.slot = next(slots)
        slot = local.slot
        try:
            entry, ok, name, text = attempt(item, local, lambda t: bars.status(slot, t))
        except web.ServiceDown as e:
            budget.stop(str(e))
            return None
        with lock:
            entries.append(entry)
            if note:
                bars.note = note(entries)
        bars.done(slot, name, text, ok=ok)
        return entry

    left = 0
    pool = ThreadPoolExecutor(workers)
    try:
        for future in as_completed([pool.submit(work, item) for item in todo]):
            left += future.result() is None
    finally:   # on an error, do not work through the rest of the queue first
        pool.shutdown(wait=True, cancel_futures=True)
        bars.close()
    return entries, left


class Store:
    def __init__(self, folder: Path, key: str):
        self.folder, self.key = folder, key   # key: the id field of the rows ("doc_id", "article_id")
        self._lock = threading.Lock()

    def _rows(self, name: str) -> Iterator[dict]:
        path = self.folder / name
        return iter_appended(path) if path.is_file() else iter(())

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
