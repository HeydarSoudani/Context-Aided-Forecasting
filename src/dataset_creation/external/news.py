"""The usable articles of forecast-news: those any stage may read. English (fastText lid.176, P >= ``english_min_prob``) and at
least ``min_words`` words long; nothing else is asked of an article, and no topic.

``fill`` finds those of some days and hands them on to be stored, a day at a time (shared/pool/store.py). A day that is stored with
the present options is not read again, so each day is read once, whichever stage and dataset needs it first.
"""

import os
from typing import Callable, Iterable

from dataset_creation.external import forecast_news
from dataset_creation.schema import DATE_RULE, Doc
from utils import console

# Used when ``news`` of the config does not set them.
DEFAULT_OPTIONS = {
    "english_min_prob": 0.8,     # fastText P(English)
    "min_words": 50,             # shorter articles (stubs, captions, paywalls) never enter
}
WORKERS = 4   # days read at once (news.workers)


def options(cfg: dict) -> dict:
    """The options of ``news`` in a resolved config, over DEFAULT_OPTIONS."""
    news = cfg.get("news") or {}
    return {k: news.get(k, v) for k, v in DEFAULT_OPTIONS.items()}


def settings(opts: dict) -> dict:
    """What the stored articles of a day depend on."""
    return {"options": opts, "date_rule": DATE_RULE}


def row_of(doc: Doc, day: str) -> dict:
    """An article as it is stored."""
    return {"id": doc.doc_id, "title": doc.title, "content": doc.text, "date": doc.available or day, "url": doc.url,
            "part": "forecast_news", "available_by_design": False}


def usable(day: str, opts: dict) -> tuple[list[dict], dict]:
    """(the usable articles of a downloaded day, the counts)."""
    from dataset_creation.external import language

    n_all, articles = 0, []
    for doc in forecast_news.iter_day(day):
        n_all += 1
        if len(doc.text.split()) >= opts["min_words"]:
            articles.append(doc)
    probs = language.english_prob([f"{d.title} {d.text}" for d in articles]) if articles else []
    english = [row_of(d, day) for d, p in zip(articles, probs) if p >= opts["english_min_prob"]]
    return english, {"articles": n_all, "long_enough": len(articles), "usable": len(english)}


def _one(day: str, opts: dict, write: Callable) -> None:
    write(day, *usable(day, opts), settings(opts))


def fill(days: Iterable[str], opts: dict, workers: int, stored: Callable[[str, dict], bool], write: Callable) -> dict:
    """Stores the usable articles of those of ``days`` that are downloaded and not stored yet; the counts.
    ``stored(day, settings)``; ``write(day, rows, counts, settings)``."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    here = sorted(set(days) & set(forecast_news.local_days()))
    todo = [d for d in here if not stored(d, settings(opts))]
    workers = max(1, min(workers, len(todo), int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)))
    if todo:
        bar = console.step_bar(len(todo), "forecast-news: the usable articles", unit="day")
        if workers == 1:
            for day in todo:
                _one(day, opts, write)
                bar.update()
        else:
            with ProcessPoolExecutor(workers) as pool:
                for future in as_completed([pool.submit(_one, day, opts, write) for day in todo]):
                    future.result()
                    bar.update()
        bar.close()
    return {"days": len(here), "read_now": len(todo)}
