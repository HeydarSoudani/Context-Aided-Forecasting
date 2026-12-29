"""forecast-news (HF shash42/forecast-news, Apache-2.0): FutureSim's corpus.

31.9M CC-News articles, 2016-08-26 .. 2026-09-30, one folder per day:
``YYYY/MM/DD/articles_b0000.parquet`` (also ``articles.jsonl`` and ``headlines_b0000.json``,
which hold the same articles and are not downloaded). Parquet columns:
id, title, source, date (crawl date), date_publish, date_modify, url, content, authors, description.

We do not copy the whole corpus: ``fetch`` downloads the parquet files of the days the cases need (windows.py): stage articles
those of the cases with a T0, stage reference those its judge searches (--judge). They go into ``data_raw/corpora/forecast-news/YYYY/MM/DD/``. The datasets'
own documents are looked up in them (``external/lookup.py``). What of them is usable, and the
search among them: ``news_search.py``.
"""

import json
from pathlib import Path
from typing import Iterable, Iterator

from dataset_creation import windows
from dataset_creation.schema import Doc
from utils import console, web
from utils.paths import CORPUS_ROOT

HF_REPO = "shash42/forecast-news"
INFO = {"hf_repo": HF_REPO, "license": "Apache-2.0", "first_day": "2016-08-26", "last_day": "2026-09-30"}
ROOT = CORPUS_ROOT / "forecast-news"
ABSENT_FILE = ROOT / "not_in_repository.json"   # days the repository does not have (gaps in the crawl)
COLUMNS = ["id", "title", "source", "date", "date_publish", "url", "content"]


def _iso(d) -> str | None:
    return d.isoformat() if d is not None else None


def days_between(start: str, end: str) -> list[str]:
    """Every day in [start, end], clipped to the corpus's own range."""
    return windows.days_between(max(start, INFO["first_day"]), min(end, INFO["last_day"]))


def days_needed(spans: Iterable[tuple[str, str]]) -> list[str]:
    """The union of the given spans (first day, last day)."""
    return sorted({d for span in set(spans) for d in days_between(*span)})


def day_dir(day: str) -> Path:
    return ROOT / day.replace("-", "/")


def local_days() -> list[str]:
    """The days already downloaded."""
    return sorted("-".join(p.parent.relative_to(ROOT).parts) for p in ROOT.glob("*/*/*/articles_b*.parquet"))


def absent_days() -> set[str]:
    """The days we asked the repository for and it does not have."""
    return set(json.loads(ABSENT_FILE.read_text())) if ABSENT_FILE.is_file() else set()


def download(days: list[str], workers: int = 8) -> list[str]:
    """Fetch the parquet files of ``days`` that are not there yet; returns the days fetched.

    Resumable: a day whose parquet already exists is skipped. A day the repository does not
    have is remembered in ``not_in_repository.json`` and not asked for again.
    """
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import disable_progress_bars

    have, absent = set(local_days()), absent_days()
    todo = [d for d in days if d not in have and d not in absent]
    if not todo:
        return []
    disable_progress_bars()   # one bar over the months instead of one per file
    ROOT.mkdir(parents=True, exist_ok=True)
    # one month per call: small enough to resume, large enough to keep the HF API calls few
    by_month: dict[str, list[str]] = {}
    for d in todo:
        by_month.setdefault(d[:7], []).append(d)
    api = HfApi()
    bar = console.step_bar(len(by_month), "forecast-news: months", unit="month")
    fetched = 0
    for month, month_days in sorted(by_month.items()):
        listed = {"-".join(f.path.split("/")[:3]) for f in api.list_repo_tree(HF_REPO, path_in_repo=month.replace("-", "/"),
                                                                               repo_type="dataset", recursive=True)
                  if f.path.split("/")[-1].startswith("articles_b") and f.path.endswith(".parquet")}
        missing = [d for d in month_days if d not in listed]
        if missing:
            absent.update(missing)
            ABSENT_FILE.write_text(json.dumps(sorted(absent)))
        patterns = [f"{d.replace('-', '/')}/articles_b*.parquet" for d in month_days if d in listed]
        if patterns:
            snapshot_download(HF_REPO, repo_type="dataset", local_dir=ROOT, allow_patterns=patterns, max_workers=workers)
            fetched += len(patterns)
        bar.note = f"{fetched} days fetched, {len(absent)} not in the repository"
        bar.update()
    bar.close()
    now = set(local_days())
    return [d for d in todo if d in now]


def fetch(needed: dict[str, Iterable[str]], online: bool | None = None) -> tuple[dict[str, dict], str]:
    """Download the days that are not there yet, and the language model the search needs. ``needed``: dataset -> its days;
    ``online``: whether huggingface.co answers (None: asked, and only when something is missing). When the download fails the days
    present are used. Returns each dataset's metrics and the line to print: both say how many days are missing."""
    from dataset_creation.external import language

    needed = {k: sorted(set(v)) for k, v in needed.items()}
    days = sorted(set().union(*needed.values())) if needed else []
    have, absent = set(local_days()), absent_days()
    fetched, error = [], ""
    if days and (not language.MODEL_PATH.is_file() or any(d not in have and d not in absent for d in days)):
        online = web.reachable("https://huggingface.co/") if online is None else online
        if online:
            try:
                language.download()
                fetched = download(days)
            except Exception as e:   # the days present are still usable: say so and go on
                error = f"{type(e).__name__}: {e}"
            have, absent = set(local_days()), absent_days()
    missing = {d for d in days if d not in have and d not in absent}
    metrics = {dataset: {"days_needed": len(own), "days_present": sum(d in have for d in own),
                         "days_not_in_repository": sum(d in absent for d in own),
                         "days_missing": sum(d in missing for d in own)}
               for dataset, own in needed.items() if own}
    text = f"{sum(d in have for d in days):,}/{len(days):,} days present"
    if days:
        text += f" ({days[0]} .. {days[-1]})"
    if fetched:
        text += f"; {len(fetched)} fetched now"
    if absent & set(days):
        text += f"; {len(absent & set(days))} not in the repository"
    if missing:
        text += f"; {len(missing)} MISSING" + ("" if online else " (huggingface.co is not reachable from here)")
    if error:
        text += f"; DOWNLOAD FAILED ({error}): going on with the days present, run the stage again"
    return metrics, text


def doc_of(row: dict, day: str) -> Doc:
    """One parquet row (``COLUMNS``) of a day as a document."""
    return Doc(
        doc_id=f"forecast_news/{row['id']}",
        text=row["content"] or "",
        title=row["title"] or "",
        url=row["url"] or "",
        source=row["source"] or "",
        published=_iso(row["date_publish"]),
        crawled=_iso(row["date"]),
        meta={"partition": day},
    )


def iter_day(day: str) -> Iterator[Doc]:
    """The articles of one downloaded day."""
    import pyarrow.parquet as pq

    for path in sorted(day_dir(day).glob("articles_b*.parquet")):
        table = pq.read_table(path, columns=COLUMNS)
        for row in table.to_pylist():
            yield doc_of(row, day)
