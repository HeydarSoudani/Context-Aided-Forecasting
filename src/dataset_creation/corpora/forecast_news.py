"""forecast-news (HF shash42/forecast-news, Apache-2.0): FutureSim's corpus.

31.9M CC-News articles, 2016-08-26 .. 2026-09-30, one folder per day:
``YYYY/MM/DD/articles_b0000.parquet`` (also ``articles.jsonl`` and ``headlines_b0000.json``,
which hold the same articles and are not downloaded). Parquet columns:
id, title, source, date (crawl date), date_publish, date_modify, url, content, authors, description.

We do not copy the whole corpus. Stage source downloads the parquet files of the days the cases
need (``days_needed``: the union of [T1 - window_before_days, T1 + window_after_days] over the
dated datasets) into ``CAF_CORPUS_ROOT/forecast-news/YYYY/MM/DD/``; it then looks the datasets'
own documents up in them (``recovery/lookup.py``). Stage corpus chooses from these days the
articles that enter the merged corpus (``stages/corpus/select.py``).
"""

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Iterator

from dataset_creation.pipeline import console
from dataset_creation.schema import Doc
from utils.paths import CORPUS_ROOT

HF_REPO = "shash42/forecast-news"
INFO = {"hf_repo": HF_REPO, "license": "Apache-2.0", "first_day": "2016-08-26", "last_day": "2026-09-30"}
FIRST_DAY, LAST_DAY = date.fromisoformat(INFO["first_day"]), date.fromisoformat(INFO["last_day"])
ROOT = CORPUS_ROOT / "forecast-news"
ABSENT_FILE = ROOT / "not_in_repository.json"   # days the repository does not have (gaps in the crawl)
COLUMNS = ["id", "title", "source", "date", "date_publish", "url", "content", "description"]


def _iso(d) -> str | None:
    return d.isoformat() if d is not None else None


def days_between(start: str, end: str) -> list[str]:
    """Every day in [start, end], clipped to the corpus's own range."""
    a = max(date.fromisoformat(start), FIRST_DAY)
    b = min(date.fromisoformat(end), LAST_DAY)
    return [(a + timedelta(n)).isoformat() for n in range((b - a).days + 1)]


def days_needed(t1s: Iterable[str], before: int, after: int) -> list[str]:
    """The union of the windows [T1 - before, T1 + after] of the given resolution dates."""
    days: set[str] = set()
    for t1 in t1s:
        d = date.fromisoformat(t1)
        days.update(days_between((d - timedelta(before)).isoformat(), (d + timedelta(after)).isoformat()))
    return sorted(days)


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


def month_articles() -> dict[str, int]:
    """month (YYYY-MM) -> articles downloaded, from the parquet metadata (fast)."""
    import pyarrow.parquet as pq

    out: dict[str, int] = {}
    for day in local_days():
        for path in day_dir(day).glob("articles_b*.parquet"):
            out[day[:7]] = out.get(day[:7], 0) + pq.ParquetFile(path).metadata.num_rows
    return out


def iter_day(day: str) -> Iterator[Doc]:
    """The articles of one downloaded day."""
    import pyarrow.parquet as pq

    for path in sorted(day_dir(day).glob("articles_b*.parquet")):
        table = pq.read_table(path, columns=COLUMNS)
        for row in table.to_pylist():
            yield Doc(
                doc_id=f"forecast_news/{row['id']}",
                text=row["content"] or "",
                title=row["title"] or "",
                url=row["url"] or "",
                source=row["source"] or "",
                published=_iso(row["date_publish"]),
                crawled=_iso(row["date"]),
                meta={"partition": day, **({"description": row["description"]} if row["description"] else {})},
            )


def documents(cfg: dict) -> Iterable[Doc]:
    """Every article of the downloaded days, or of ``cfg['days']`` when given."""
    for day in cfg.get("days") or local_days():
        yield from iter_day(day)
