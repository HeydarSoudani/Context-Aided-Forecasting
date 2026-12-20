"""One pass over the documents to do: a thread pool, one bar, and a time budget."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from dataset_creation.pipeline import console
from dataset_creation.recovery import web


class Budget:
    """The time a ``complete`` step may take (``max_hours``; None = no limit)."""

    def __init__(self, max_hours: float | None):
        self.start = time.monotonic()
        self.deadline = self.start + 3600 * max_hours if max_hours else None

    def over(self) -> bool:
        return self.deadline is not None and time.monotonic() > self.deadline

    def hours(self) -> float:
        return round((time.monotonic() - self.start) / 3600, 2)


def run_pass(todo: list, attempt: Callable, *, label: str, workers: int, budget: Budget | None = None,
             setup: Callable | None = None, note: Callable[[list[dict]], str] | None = None) -> tuple[list[dict], int]:
    """Run ``attempt(item, local, status) -> (entry, ok)`` on every item; returns the entries and
    how many items were not started because the budget ran out (left for the next run).

    ``local`` is the worker's own state: ``local.session`` (a requests session) and whatever
    ``setup(local)`` adds. ``status(text)`` shows what the worker is on. ``attempt`` records its
    own result (so a stopped run loses nothing). ``note(entries)`` is shown on the bar."""
    import requests

    if not todo:
        return [], 0
    local, lock, slots = threading.local(), threading.Lock(), iter(range(workers))
    bars = console.worker_bars(len(todo), label, workers)
    entries: list[dict] = []

    def work(item):
        if budget is not None and budget.over():
            return None
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.headers["User-Agent"] = web.USER_AGENT
            if setup:
                setup(local)
            with lock:
                local.slot = next(slots)
        slot = local.slot
        entry, ok, name, text = attempt(item, local, lambda t: bars.status(slot, t))
        with lock:
            entries.append(entry)
            if note:
                bars.note = note(entries)
        bars.done(slot, name, text, ok=ok)
        return entry

    out_of_time = 0
    try:
        with ThreadPoolExecutor(workers) as pool:
            for future in as_completed([pool.submit(work, item) for item in todo]):
                out_of_time += future.result() is None
    finally:
        bars.close()
    return entries, out_of_time
