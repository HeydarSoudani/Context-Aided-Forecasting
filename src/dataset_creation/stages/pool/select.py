"""Stage pool, step 1, select: which forecast-news articles enter the merged pool, by topic,
time and language only.

One month at a time; the months not done yet run in a pool of ``pool.workers`` processes:

  1. Cases: every case of a dataset with ``pool.select: true`` (data_build/0_source/<dataset>/cases.jsonl),
     without those ``pool.skip_never_wrong`` leaves out (``selects`` of windows.py), whose window (``Days.pool`` of windows.py: T1 - 2 x days_before to T1 + days_after) overlaps the month.
  2. Articles: the month's downloaded articles with at least ``min_words`` words whose language
     fastText (lid.176) identifies as English with P >= ``english_min_prob``.
  3. Topic: a BM25 model of these articles (title + first ``score_words`` words) is built in
     memory and thrown away; each case's query (``query_of``: the question three times, the background and
     the first paragraph of the resolution criteria; never y, y_hat or causes) keeps its ``per_case_per_month`` best articles dated inside its
     window (a share of it when the window covers part of the month). Only articles with a
     positive score count.
  4. Background (``background: true``): as many random English articles of the same days as
     topic-selected ones, so the pool is not only on-topic.

Writes data_build/1_pool/selection/forecast_news/<YYYY-MM>.jsonl, one row per article, in the
row format of the pool (build.py) plus ``selected_by`` ([case_id, rank, score], ...) or
``background: true``; and <YYYY-MM>.stats.json with the counts and the signature of the cases
it used. A month is ``done`` while its cases, their queries and windows, the options, the date rule
(``schema.DATE_RULE``) and its downloaded days are the ones it was selected with; else it is ``stale`` and selected again.

Memory: a month holds its English articles and their BM25 index in memory; the pilot month (88k
articles) peaked at ~2 GB, the largest (581k) is estimated at ~15 GB. ``pool.workers`` months
run at once.
"""

import hashlib
import json
import logging
import math
import os
import random
import re
import time
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from dataset_creation.external import forecast_news
from dataset_creation.pipeline.paths import POOL_ROOT, DatasetPaths
from dataset_creation.schema import DATE_RULE
from dataset_creation.windows import Days, selects
from utils import console
from utils import progress
from utils.io import iter_jsonl, read_json, write_json, write_jsonl

SELECTION_DIR = POOL_ROOT / "selection" / "forecast_news"

# Used when the config's defaults.pool does not set them.
DEFAULT_OPTIONS = {
    "per_case_per_month": 100,   # best articles a case keeps per month of its window
    "background": False,         # add as many random same-day English articles
    "english_min_prob": 0.8,     # fastText P(English)
    "min_words": 50,             # shorter articles (stubs, captions, paywalls) never enter
    "score_words": 400,          # words of the content scored with BM25 (after the title)
    "seed": 0,
}
WORKERS = 4   # months selected at once (pool.workers)
QUESTION_WEIGHT = 3   # times the question is in the query (BM25 counts a repeated word again)
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")   # an HTML tag; not the "<5%" of a threshold


@dataclass(frozen=True)
class CaseWindow:
    case_id: str
    query: str
    start: str   # first day of the window (YYYY-MM-DD)
    end: str     # last day of the window


def options(config: Path) -> dict:
    """The selection options: ``defaults.pool`` of the config over DEFAULT_OPTIONS."""
    with open(config, encoding="utf-8") as f:
        pool = ((yaml.safe_load(f) or {}).get("defaults") or {}).get("pool") or {}
    return {k: pool.get(k, v) for k, v in DEFAULT_OPTIONS.items()}


def first_paragraph(text: str) -> str:
    """The first line with words. OpenForesight's criteria are an HTML list: its first item, without the tags."""
    lines = (" ".join(_TAG.sub(" ", line).split()) for line in (text or "").splitlines())
    return next((line for line in lines if re.search(r"\w", line)), "")


def query_of(case: dict) -> str:
    """What BM25 looks for. The question counts most: long criteria (what a market does in every special case) would
    outweigh its few words, and find articles on their wording instead of its subject. Their first paragraph says what is asked."""
    parts = [case.get("question")] * QUESTION_WEIGHT + [case.get("background"), first_paragraph(case.get("resolution_criteria"))]
    return "\n".join(p.strip() for p in parts if p and p.strip())


def case_windows(config: Path, days: Days) -> list[CaseWindow]:
    """The window of every case that selects articles (``selects`` of windows.py)."""
    from dataset_creation import registry
    from utils.yaml_config import load_config

    out = []
    for dataset in registry.DATASETS:
        cfg = load_config(config, dataset)["pool"]
        if not cfg.get("select", True):
            continue
        path = DatasetPaths(dataset).stage_file("source")
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run stage source first")
        for case in iter_jsonl(path):
            if not case.get("t1") or not selects(cfg, case.get("meta") or {}):
                continue
            out.append(CaseWindow(case["case_id"], query_of(case), *days.pool(case["t1"])))
    return out


def month_bounds(month: str) -> tuple[str, str]:
    y, m = map(int, month.split("-"))
    return f"{month}-01", f"{month}-{monthrange(y, m)[1]:02d}"


def months_needed(windows: list[CaseWindow]) -> list[str]:
    """The months with downloaded days inside at least one window."""
    local = forecast_news.local_days()
    months = set()
    for w in windows:
        months.update(d[:7] for d in local if w.start <= d <= w.end)
    return sorted(months)


def cases_of_month(windows: list[CaseWindow], month: str) -> list[CaseWindow]:
    first, last = month_bounds(month)
    return [w for w in windows if w.start <= last and w.end >= first]


def signature(windows: list[CaseWindow], opts: dict) -> str:
    """Changes when a case, its query or its window changes, an option does, or the date rule
    (``schema.DATE_RULE``: the articles' dates decide which are inside a window)."""
    h = hashlib.sha1(json.dumps({**opts, "date_rule": DATE_RULE}, sort_keys=True).encode())
    for w in sorted(windows, key=lambda w: w.case_id):
        h.update(f"{w.case_id}\t{w.start}\t{w.end}\t{w.query}\n".encode())
    return h.hexdigest()


def month_file(month: str) -> Path:
    return SELECTION_DIR / f"{month}.jsonl"


def stats_file(month: str) -> Path:
    return SELECTION_DIR / f"{month}.stats.json"


def month_state(windows: list[CaseWindow], month: str, opts: dict, local_days: list[str] | None = None) -> str:
    """``done``, ``stale`` (selected for other cases or options, or from other days) or ``missing``."""
    if not (month_file(month).is_file() and stats_file(month).is_file()):
        return "missing"
    stats = read_json(stats_file(month))
    days = sum(d[:7] == month for d in (forecast_news.local_days() if local_days is None else local_days))
    same = stats.get("signature") == signature(cases_of_month(windows, month), opts) and stats.get("days") == days
    return "done" if same else "stale"


def _quota(w: CaseWindow, month: str, per_month: int) -> int:
    first, last = month_bounds(month)
    a, b = max(w.start, first), min(w.end, last)
    overlap = (date.fromisoformat(b) - date.fromisoformat(a)).days + 1
    days = (date.fromisoformat(last) - date.fromisoformat(first)).days + 1
    return max(1, math.ceil(per_month * overlap / days))


def scored_text(title: str | None, text: str | None, words: int) -> str:
    """What BM25 scores of an article: its title and the first ``words`` words of its text."""
    return f"{title or ''}\n{' '.join((text or '').split()[:words])}"


def bm25_index(texts: list[str]) -> tuple:
    """(tokenizer, BM25 index) of the texts, in memory."""
    import bm25s
    import Stemmer

    logging.getLogger("bm25s").setLevel(logging.WARNING)
    tokenizer = bm25s.tokenization.Tokenizer(stemmer=Stemmer.Stemmer("english"), stopwords="en")
    bm25 = bm25s.BM25()
    bm25.index(tokenizer.tokenize(texts, update_vocab=True, return_as="ids", show_progress=False), show_progress=False)
    return tokenizer, bm25


def select_month(month: str, windows: list[CaseWindow], opts: dict, threads: int = 1) -> dict:
    """Select the articles of one month; writes its rows and stats; returns the stats."""
    import numpy as np

    from dataset_creation.external import language

    t_start = time.time()
    tag = f"{month}:"
    say, StepBar = console.detail, lambda total, desc, unit, report_every: console.step_bar(total, desc, unit)

    def took() -> str:
        return time.strftime("%H:%M:%S", time.gmtime(time.time() - t_start))
    cases = cases_of_month(windows, month)
    days = [d for d in forecast_news.local_days() if d[:7] == month]
    stats = {"month": month, "days": len(days), "cases": len(cases), "options": opts,
             "signature": signature(cases, opts)}

    # 2. the month's long-enough English articles
    say(f"{tag} {len(cases)} cases, {len(days)} days")
    articles, n_all, n_long = [], 0, 0
    bar = StepBar(len(days), f"{tag} reading days", unit="day", report_every=0.25)
    for day in days:
        for doc in forecast_news.iter_day(day):
            n_all += 1
            if len(doc.text.split()) < opts["min_words"]:
                continue
            n_long += 1
            articles.append((day, doc))
        bar.note = f"{n_all:,} articles, {n_long:,} long enough"
        bar.update()
    bar.close()
    probs, chunk = [], 20000
    bar = StepBar(len(articles), f"{tag} language ID", unit="art", report_every=0.25)
    for i in range(0, len(articles), chunk):
        part = articles[i:i + chunk]
        probs += language.english_prob([f"{d.title} {d.text}" for _, d in part])
        bar.note = f"{sum(p >= opts['english_min_prob'] for p in probs):,} English"
        bar.update(len(part))
    bar.close()
    articles = [a for a, p in zip(articles, probs) if p >= opts["english_min_prob"]]
    stats.update(articles=n_all, long_enough=n_long, english=len(articles))

    # 3. topic: in-memory BM25, best articles of each case inside its window
    selected: dict[int, list] = {}
    if articles and cases:
        texts = [scored_text(d.title, d.text, opts["score_words"]) for _, d in articles]
        say(f"{tag} BM25 index of {len(texts):,} English articles ... [{took()}]")
        tokenizer, retriever = bm25_index(texts)
        del texts
        say(f"{tag} BM25 index done [{took()}]")
        dates = np.array([d.available or day for day, d in articles])
        groups: dict[tuple[str, str], list[CaseWindow]] = {}
        for w in cases:
            groups.setdefault((w.start, w.end), []).append(w)
        bar = StepBar(len(cases), f"{tag} scoring cases", unit="case", report_every=0.25)
        for (start, end), group in groups.items():
            mask = (dates >= start) & (dates <= end)
            if not mask.any():
                bar.update(len(group))
                continue
            weights = None if mask.all() else mask.astype(np.float32)
            for c in range(0, len(group), 50):   # in chunks, so the progress moves
                chunk = group[c:c + 50]
                quotas = [_quota(w, month, opts["per_case_per_month"]) for w in chunk]
                k = min(max(quotas), int(mask.sum()))
                q = tokenizer.tokenize([w.query for w in chunk], update_vocab=False, return_as="ids", show_progress=False)
                idx, scores = retriever.retrieve(q, k=k, show_progress=False, n_threads=threads, weight_mask=weights)
                for w, quota, row_idx, row_scores in zip(chunk, quotas, idx, scores):
                    rank = 0
                    for i, s in zip(row_idx[:quota], row_scores[:quota]):
                        if s <= 0:
                            break
                        rank += 1
                        selected.setdefault(int(i), []).append([w.case_id, rank, round(float(s), 3)])
                bar.note = f"{len(selected):,} articles selected"
                bar.update(len(chunk))
        bar.note = f"{len(selected):,} articles selected"
        bar.close()
    stats["cases_with_articles"] = len({c[0] for v in selected.values() for c in v})
    stats["selected"] = len(selected)

    # 4. background: as many random English articles of the same days
    background: list[int] = []
    if opts["background"] and selected:
        rng = random.Random(f"{opts['seed']}-{month}")
        per_day: dict[str, list[int]] = {}
        for i, (day, _) in enumerate(articles):
            per_day.setdefault(day, []).append(i)
        wanted: dict[str, int] = {}
        for i in selected:
            wanted[articles[i][0]] = wanted.get(articles[i][0], 0) + 1
        for day, n in sorted(wanted.items()):
            pool = [i for i in per_day[day] if i not in selected]
            background += rng.sample(pool, min(n, len(pool)))
    stats["background"] = len(background)

    def row(i: int) -> dict:
        _, doc = articles[i]
        out = {"id": doc.doc_id, "title": doc.title, "content": doc.text, "date": doc.available,
               "url": doc.url, "part": "forecast_news", "available_by_design": False}
        if i in selected:
            out["selected_by"] = selected[i]
        else:
            out["background"] = True
        return out

    order = sorted([*selected, *background], key=lambda i: (articles[i][1].available or "", articles[i][1].doc_id))
    write_jsonl(month_file(month), (row(i) for i in order))
    stats["seconds"] = round(time.time() - t_start, 1)
    write_json(stats_file(month), stats)
    say(f"{tag} done: {stats['selected']:,} selected for {stats['cases_with_articles']} cases, "
        f"{stats['background']:,} background [{took()}]")
    return stats


def _quiet() -> None:
    progress.QUIET = True   # several months at once: their own lines would interleave


def plan(config: Path, days: Days) -> tuple[dict, list[CaseWindow], list[str], list[str]]:
    """(options, windows, the months the cases need, those of them that are not done)."""
    opts, windows = options(config), case_windows(config, days)
    months, local = months_needed(windows), forecast_news.local_days()
    return opts, windows, months, [m for m in months if month_state(windows, m, opts, local) != "done"]


def run(config: Path, days: Days, workers: int = WORKERS) -> str:
    """Select every month that is not done; returns the line to print."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    opts, windows, months, todo = plan(config, days)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    workers = max(1, min(workers, len(todo), cpus))
    if len(todo) == 1 or (todo and workers == 1):
        for m in todo:   # in this process, with the month's own bars
            select_month(m, windows, opts, threads=cpus)
    elif todo:
        console.detail(f"{len(todo)} of {len(months)} months to select, {workers} at once")
        bar = console.step_bar(len(todo), "months", unit="month")
        counts = {"selected": 0, "background": 0}
        with ProcessPoolExecutor(workers, initializer=_quiet) as pool:
            futures = {pool.submit(select_month, m, [w for w in cases_of_month(windows, m)], opts,
                                   max(1, cpus // workers)): m for m in todo}
            for future in as_completed(futures):
                stats = future.result()
                counts = {k: counts[k] + stats[k] for k in counts}
                bar.note = f"last {futures[future]}; {counts['selected']:,} selected, {counts['background']:,} background"
                bar.update()
        bar.close()
    stats = [read_json(stats_file(m)) for m in months]
    return (f"{len(months)} months for {len(windows):,} cases: {len(todo)} selected now, "
            f"{len(months) - len(todo)} already done; {sum(s['selected'] for s in stats):,} selected + "
            f"{sum(s['background'] for s in stats):,} background articles (before duplicates)")
