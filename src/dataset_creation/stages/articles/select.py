"""Stage articles, step 1, select: which forecast-news articles enter the merged pool, by topic,
time and language only.

One month at a time; the months not done yet run in a pool of ``articles.workers`` processes:

  1. Cases: every case of a dataset with ``articles.select: true`` (data_build/0_questions/<dataset>/cases.jsonl),
     without those ``articles.skip_never_wrong`` leaves out (``selects`` of windows.py), whose window (``Days.pool`` of windows.py: T1 - 2 x days_before to T1 + days_after) overlaps the month.
  2. Articles: the month's downloaded articles with at least ``min_words`` words whose language
     fastText (lid.176) identifies as English with P >= ``english_min_prob``. The probabilities are kept
     (``english_probs``), so a month is read by the model once.
  3. Topic: a BM25 model of these articles (title + first ``score_words`` words) is built in
     memory and thrown away; each case's query (``query_of``: the question three times, the background and
     the first paragraph of the resolution criteria; never y, y_hat or causes) keeps its ``per_case_per_month`` best articles dated inside its
     window (a share of it when the window covers part of the month). Only articles with a
     positive score count.
Writes data_build/1_articles/selection/forecast_news/<YYYY-MM>.jsonl, one row per article, in the
row format of the pool (build.py) plus ``selected_by`` ([case_id, rank, score], ...); and <YYYY-MM>.stats.json with the
counts, what the month was selected with (``settings``: the options, the date rule ``schema.DATE_RULE``, its downloaded
days) and the ``signature`` of each case's query and window. A month is ``done`` while these are the present ones. Which
articles a case gets does not depend on the other cases, so when only the cases changed (``more_cases``) the month is
read for the new or changed ones, and the rows of the others stay; with other settings it is selected again for all.

Memory: a month holds its English articles and their BM25 index in memory; the pilot month (88k
articles) peaked at ~2 GB, the largest (581k) is estimated at ~15 GB. ``articles.workers`` months
run at once.
"""

import hashlib
import json
import logging
import math
import os
import re
import time
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from dataset_creation.external import forecast_news
from dataset_creation.pipeline.paths import POOL_ROOT, DatasetPaths, with_cases
from dataset_creation.schema import DATE_RULE
from dataset_creation.windows import Days, selects
from utils import console
from utils import progress
from utils.io import iter_jsonl, read_json, write_json, write_jsonl

SELECTION_DIR = POOL_ROOT / "selection" / "forecast_news"
ENGLISH_DIR = POOL_ROOT / "selection" / "english"   # per month, P(English) of its long-enough articles

# Used when the config's defaults.articles does not set them.
DEFAULT_OPTIONS = {
    "per_case_per_month": 100,   # best articles a case keeps per month of its window
    "english_min_prob": 0.8,     # fastText P(English)
    "min_words": 50,             # shorter articles (stubs, captions, paywalls) never enter
    "score_words": 400,          # words of the content scored with BM25 (after the title)
}
WORKERS = 4   # months selected at once (articles.workers)
QUESTION_WEIGHT = 3   # times the question is in the query (BM25 counts a repeated word again)
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")   # an HTML tag; not the "<5%" of a threshold


@dataclass(frozen=True)
class CaseWindow:
    case_id: str
    query: str
    start: str   # first day of the window (YYYY-MM-DD)
    end: str     # last day of the window


def options(config: Path) -> dict:
    """The selection options: ``defaults.articles`` of the config over DEFAULT_OPTIONS."""
    with open(config, encoding="utf-8") as f:
        pool = ((yaml.safe_load(f) or {}).get("defaults") or {}).get("articles") or {}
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
    from utils.yaml_config import load_config

    out = []
    for dataset in with_cases():
        cfg = load_config(config, dataset)["articles"]
        if not cfg.get("select", True):
            continue
        path = DatasetPaths(dataset).stage_file("questions")
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run stage questions first")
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


def signature(w: CaseWindow) -> str:
    """Changes when the query or the window of a case does."""
    return hashlib.sha1(f"{w.start}\t{w.end}\t{w.query}".encode()).hexdigest()[:12]


def settings(opts: dict, days: list[str]) -> dict:
    """What a month's selection depends on, beside its cases (the date rule decides which articles are inside a window)."""
    return {"options": opts, "date_rule": DATE_RULE, "days": days}


def month_file(month: str) -> Path:
    return SELECTION_DIR / f"{month}.jsonl"


def stats_file(month: str) -> Path:
    return SELECTION_DIR / f"{month}.stats.json"


def days_of(month: str, local_days: list[str]) -> list[str]:
    return [d for d in local_days if d[:7] == month]


def month_state(windows: list[CaseWindow], month: str, opts: dict, local_days: list[str] | None = None) -> str:
    """``done``, ``more_cases`` (cases are new, changed or gone), ``stale`` (other options or days) or ``missing``."""
    if not (month_file(month).is_file() and stats_file(month).is_file()):
        return "missing"
    stats, local = read_json(stats_file(month)), forecast_news.local_days() if local_days is None else local_days
    if stats.get("settings") != settings(opts, days_of(month, local)):
        return "stale"
    return "done" if stats["signatures"] == {w.case_id: signature(w) for w in cases_of_month(windows, month)} else "more_cases"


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


def english_probs(month: str, days: list[str], min_words: int, articles: list) -> list[float]:
    """P(English) of the month's long-enough articles, in their order: from its file, else from the model. The file holds
    for the same days and the same least length."""
    import numpy as np

    from dataset_creation.external import language

    path = ENGLISH_DIR / f"{month}.npz"
    made_of = json.dumps([language.MODEL_NAME, min_words, days])
    if path.is_file():
        with np.load(path) as kept:
            if str(kept["made_of"]) == made_of and len(kept["probs"]) == len(articles):
                return kept["probs"].tolist()
    probs, chunk = [], 20000
    bar = console.step_bar(len(articles), f"{month}: language ID", unit="art")
    for i in range(0, len(articles), chunk):
        probs += language.english_prob([f"{d.title} {d.text}" for _, d in articles[i:i + chunk]])
        bar.update(len(articles[i:i + chunk]))
    bar.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, made_of=made_of, probs=np.array(probs, dtype=np.float64))
    tmp.replace(path)
    return probs


def select_month(month: str, windows: list[CaseWindow], opts: dict, threads: int = 1) -> dict:
    """Select the articles of one month, for the cases it was not selected for yet; writes its rows and stats; returns the stats."""
    import numpy as np

    t_start = time.time()
    tag = f"{month}:"
    say = console.detail

    def took() -> str:
        return time.strftime("%H:%M:%S", time.gmtime(time.time() - t_start))
    days = days_of(month, forecast_news.local_days())
    wanted = {w.case_id: signature(w) for w in cases_of_month(windows, month)}
    have = read_json(stats_file(month)) if month_state(windows, month, opts) == "more_cases" else {}
    same = {c for c, s in (have.get("signatures") or {}).items() if wanted.get(c) == s}   # these keep their rows
    cases = [w for w in cases_of_month(windows, month) if w.case_id not in same]
    rows: dict[str, dict] = {}   # doc_id -> its row, with the cases that selected it
    for row in iter_jsonl(month_file(month)) if same else ():
        row["selected_by"] = [s for s in row["selected_by"] if s[0] in same]
        if row["selected_by"]:
            rows[row["id"]] = row
    stats = {"month": month, "cases": len(wanted), "new_cases": len(cases), "settings": settings(opts, days), "signatures": wanted,
             **{k: have.get(k, 0) for k in ("articles", "long_enough", "english")}}

    # 2. the month's long-enough English articles
    say(f"{tag} {len(cases)} cases" + (f" beside the {len(same)} done" if same else "") + f", {len(days)} days")
    articles, n_all, n_long = [], 0, 0
    reading = days if cases else []   # only cases that are gone: nothing to read
    bar = console.step_bar(len(reading), f"{tag} reading days", unit="day")
    for day in reading:
        for doc in forecast_news.iter_day(day):
            n_all += 1
            if len(doc.text.split()) < opts["min_words"]:
                continue
            n_long += 1
            articles.append((day, doc))
        bar.note = f"{n_all:,} articles, {n_long:,} long enough"
        bar.update()
    bar.close()
    if cases:
        probs = english_probs(month, days, opts["min_words"], articles)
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
        bar = console.step_bar(len(cases), f"{tag} scoring cases", unit="case")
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
    for i, chosen in selected.items():
        doc = articles[i][1]
        row = rows.setdefault(doc.doc_id, {"id": doc.doc_id, "title": doc.title, "content": doc.text, "date": doc.available, "url": doc.url,
                                           "part": "forecast_news", "available_by_design": False, "selected_by": []})
        row["selected_by"] += chosen
    for row in rows.values():
        row["selected_by"].sort()   # the same file, whichever cases came first
    stats["cases_with_articles"] = len({c[0] for row in rows.values() for c in row["selected_by"]})
    stats["selected"] = len(rows)
    # the stats go last: a run that stops between the two leaves a month that is done again
    stats_file(month).unlink(missing_ok=True)
    write_jsonl(month_file(month), sorted(rows.values(), key=lambda r: (r["date"] or "", r["id"])))
    stats["seconds"] = round(time.time() - t_start, 1)
    write_json(stats_file(month), stats)
    say(f"{tag} done: {stats['selected']:,} articles for {stats['cases_with_articles']} cases [{took()}]")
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
        n_selected = 0
        with ProcessPoolExecutor(workers, initializer=_quiet) as pool:
            futures = {pool.submit(select_month, m, [w for w in cases_of_month(windows, m)], opts,
                                   max(1, cpus // workers)): m for m in todo}
            for future in as_completed(futures):
                stats = future.result()
                n_selected += stats["selected"]
                bar.note = f"last {futures[future]}; {n_selected:,} articles"
                bar.update()
        bar.close()
    stats = [read_json(stats_file(m)) for m in months]
    return (f"{len(months)} months for {len(windows):,} cases: {len(todo)} selected now, "
            f"{len(months) - len(todo)} already done; {sum(s['selected'] for s in stats):,} articles (before duplicates)")
