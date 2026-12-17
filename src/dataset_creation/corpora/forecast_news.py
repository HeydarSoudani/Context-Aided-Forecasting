"""forecast-news (HF shash42/forecast-news, Apache-2.0): FutureSim's corpus.

31.9M CC-News articles, 2016-08-26 .. 2026-09-30, one folder per day:
``YYYY/MM/DD/articles_b0000.parquet`` (also ``articles.jsonl`` and ``headlines_b0000.json``,
which hold the same articles and are not downloaded). Parquet columns:
id, title, source, date (crawl date), date_publish, date_modify, url, content, authors, description.

We do not copy the whole corpus: ``download`` fetches the parquet files of the days the
cases need (``days_needed``: the union of [T1 - window_before_days, T1 + window_after_days]
over the dated datasets), into ``CAF_CORPUS_ROOT/forecast-news/YYYY/MM/DD/``.
``select`` then chooses from these days, by topic, time and language (``selection.py``),
the articles that enter the merged corpus (``store.py``).

Command line (run stage source first: the days come from data_build/<dataset>/source/cases.jsonl
of every dataset with ``corpus.select: true``; ``source scripts/_activate.sh`` puts src/ on the path):

    python -m dataset_creation.corpora.forecast_news days        # the days needed; nothing fetched
    python -m dataset_creation.corpora.forecast_news download    # fetch them (resumable)
    python -m dataset_creation.corpora.forecast_news download --start 2026-01-01 --end 2026-01-31
    python -m dataset_creation.corpora.forecast_news months      # the months to select from, and their state
    python -m dataset_creation.corpora.forecast_news select --month 2025-03   # one month (pilot)
    python -m dataset_creation.corpora.forecast_news select --index 7         # the 8th month (Slurm array)
    python -m dataset_creation.corpora.forecast_news select --todo            # every month not done yet

``select`` is the topic + time + English selection of ``selection.py``; a month already done
for the same cases and options is skipped unless --force.
"""

import argparse
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Iterator

from dataset_creation.schema import Doc
from utils.paths import CONFIG_DIR, CORPUS_ROOT, DatasetPaths

log = logging.getLogger(__name__)

HF_REPO = "shash42/forecast-news"
INFO = {"hf_repo": HF_REPO, "license": "Apache-2.0", "first_day": "2016-08-26", "last_day": "2026-09-30"}
FIRST_DAY, LAST_DAY = date.fromisoformat(INFO["first_day"]), date.fromisoformat(INFO["last_day"])
ROOT = CORPUS_ROOT / "forecast-news"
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


def download(days: list[str], workers: int = 8) -> list[str]:
    """Fetch the parquet files of ``days`` that are not there yet; returns the days fetched.

    Resumable: a day whose parquet already exists is skipped. A day the repository does not
    have (gaps in the crawl) is logged and skipped.
    """
    from huggingface_hub import HfApi, snapshot_download

    have = set(local_days())
    todo = [d for d in days if d not in have]
    log.info("forecast-news: %d days asked, %d already here, %d to fetch -> %s", len(days), len(days) - len(todo), len(todo), ROOT)
    if not todo:
        return []
    ROOT.mkdir(parents=True, exist_ok=True)
    # one month per call: small enough to resume, large enough to keep the HF API calls few
    by_month: dict[str, list[str]] = {}
    for d in todo:
        by_month.setdefault(d[:7], []).append(d)
    api = HfApi()
    for month, month_days in sorted(by_month.items()):
        listed = {"-".join(f.path.split("/")[:3]) for f in api.list_repo_tree(HF_REPO, path_in_repo=month.replace("-", "/"),
                                                                               repo_type="dataset", recursive=True)
                  if f.path.split("/")[-1].startswith("articles_b") and f.path.endswith(".parquet")}
        missing = [d for d in month_days if d not in listed]
        if missing:
            log.warning("forecast-news: %d days of %s are not in the repository: %s", len(missing), month, missing)
        patterns = [f"{d.replace('-', '/')}/articles_b*.parquet" for d in month_days if d in listed]
        if patterns:
            snapshot_download(HF_REPO, repo_type="dataset", local_dir=ROOT, allow_patterns=patterns, max_workers=workers)
            log.info("forecast-news: %s done (%d days)", month, len(patterns))
    return [d for d in todo if d in set(local_days())]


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


def days_for_cases(config: Path) -> tuple[list[str], dict[str, str]]:
    """The days the cases of every selecting dataset need, and a line per dataset."""
    from dataset_creation import registry
    from utils.io import iter_jsonl
    from utils.yaml_config import load_config

    days: set[str] = set()
    report = {}
    for dataset in registry.DATASETS:
        cfg = load_config(config, dataset)["corpus"]
        if not cfg.get("select", True):
            report[dataset] = "skipped (corpus.select: false)"
            continue
        path = DatasetPaths(dataset).stage_file("source")
        if not path.is_file():
            raise SystemExit(f"{path} is missing: run stage source for {dataset} first")
        t1s = [c["t1"] for c in iter_jsonl(path) if c.get("t1")]
        own = days_needed(t1s, cfg["window_before_days"], cfg["window_after_days"])
        days.update(own)
        report[dataset] = f"{len(t1s)} cases, {len(own)} days ({own[0]} .. {own[-1]})" if own else f"{len(t1s)} cases, no days"
    return sorted(days), report


def _select(args) -> None:
    from dataset_creation.corpora import selection

    opts = selection.options(args.config)
    windows = selection.case_windows(args.config)
    months = selection.months_needed(windows)
    if args.command == "months":
        from utils.io import read_json

        states = {m: selection.month_state(windows, m, opts) for m in months}
        if args.pending:   # machine-readable, for the Slurm script: the months to run, one per line
            print("\n".join(m for m in months if args.force or states[m] != "done"))
            return
        n_articles = month_articles()
        sel = bg = secs = 0
        for m in months:
            line = (f"  {m}  {states[m]:8s}  {len(selection.cases_of_month(windows, m)):5d} cases"
                    f"  {n_articles.get(m, 0):8,d} articles")
            if states[m] == "done":
                st = read_json(selection.stats_file(m))
                sel, bg, secs = sel + st["selected"], bg + st["background"], secs + st["seconds"]
                line += (f"  {st['english']:8,d} English  {st['selected']:7,d} selected"
                         f"  {st['background']:7,d} background  {st['seconds'] / 60:5.1f} min")
            print(line)
        counts = {s: list(states.values()).count(s) for s in ("done", "stale", "missing")}
        todo = [m for m in months if states[m] != "done"]
        print(f"to do: {len(todo)} months, {sum(n_articles.get(m, 0) for m in todo):,} articles")
        print(f"{len(months)} months for {len(windows)} cases: {counts}; so far {sel:,} selected + {bg:,} background "
              f"articles (before duplicates), {secs / 3600:.1f} task-hours")
        return
    if args.month:
        todo = args.month
        unknown = [m for m in todo if m not in months]
        if unknown:
            raise SystemExit(f"no case window has downloaded days in {unknown}")
    elif args.index is not None:
        if not 0 <= args.index < len(months):
            raise SystemExit(f"--index {args.index}: there are {len(months)} months (0..{len(months) - 1})")
        todo = [months[args.index]]
    elif args.todo:
        todo = months
    else:
        raise SystemExit("select: give --month, --index or --todo")
    for m in todo:
        state = selection.month_state(windows, m, opts)
        if state == "done" and not args.force:
            print(f"{m}: done for these cases and options; skipped (--force to redo)")
            continue
        print(json.dumps({k: v for k, v in selection.select_month(m, windows, opts).items()
                          if k not in ("options", "signature")}))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m dataset_creation.corpora.forecast_news",
                                 description="List or fetch the forecast-news days the cases need, and select from them.")
    ap.add_argument("command", choices=["days", "download", "months", "select"])
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    ap.add_argument("--start", help="days/download: only days from this date (YYYY-MM-DD)")
    ap.add_argument("--end", help="days/download: only days up to this date (YYYY-MM-DD)")
    ap.add_argument("--workers", type=int, default=8, help="download: parallel downloads")
    ap.add_argument("--month", action="append", help="select: this month (YYYY-MM); repeatable")
    ap.add_argument("--index", type=int, help="select: the month at this position of `months` (0-based)")
    ap.add_argument("--todo", action="store_true", help="select: every month not done yet")
    ap.add_argument("--force", action="store_true", help="select: redo months already done (months --pending: list them too)")
    ap.add_argument("--pending", action="store_true", help="months: print only the months to run, one per line")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    if args.command in ("months", "select"):
        _select(args)
        return
    days, report = days_for_cases(args.config)
    days = [d for d in days if (not args.start or d >= args.start) and (not args.end or d <= args.end)]
    for dataset, line in report.items():
        print(f"  {dataset:14s} {line}")
    print(f"forecast-news: {len(days)} days needed ({days[0] if days else '-'} .. {days[-1] if days else '-'}), "
          f"{len(set(local_days()) & set(days))} already in {ROOT}")
    if args.command == "download":
        fetched = download(days, workers=args.workers)
        print(f"fetched {len(fetched)} days; {len(set(local_days()) & set(days))}/{len(days)} now present")


if __name__ == "__main__":
    main()
