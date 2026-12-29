"""The usable articles of forecast-news, and a search among them by topic.

``usable``: the articles of a month that any stage may read, English (fastText lid.176, P >= ``english_min_prob``) and with
at least ``min_words`` words. The probabilities are kept (``ENGLISH_DIR``), so a month is read by the model once, whichever
stage comes first.

``Search``: for each case the articles of some days that match its question best. Two stages use it, each with its own
folder and days: stage reference (where a source may say what was expected) and stage articles (what was written on the
outcome). It is never used for the corpus of a case, which is chosen by date only. One month at a time; the months not
done yet run in ``workers`` processes:

  1. Articles: the usable ones of the month.
  2. Topic: a BM25 model of them (title + first ``score_words`` words) is built in memory and thrown away; each case's
     query (``query_of``: the question three times, the background and the first paragraph of the resolution criteria;
     never y, y_hat or causes) keeps its ``per_case_per_month`` best articles dated inside its days (a share of it when
     they cover part of the month). Only articles with a positive score count.

Writes <folder>/<YYYY-MM>.jsonl, one row per article, in the row format of the pool (stages/articles/build.py) plus
``selected_by`` ([case_id, rank, score], ...); and <YYYY-MM>.stats.json with the counts, what the month was searched with
(``settings``: the options, the date rule ``schema.DATE_RULE``, its downloaded days) and the ``signature`` of each case's
query and days. A month is ``done`` while these are the present ones. Which articles a case gets does not depend on the
other cases, so when only the cases changed (``more_cases``) the month is read for the new or changed ones, and the rows
of the others stay; with other settings it is searched again for all. The files of a month no case needs any more go.

Memory: a month holds its English articles and their BM25 index in memory (up to ~15 GB for the largest), times ``workers``.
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

from dataset_creation.external import forecast_news
from dataset_creation.schema import DATE_RULE, Doc
from utils import console, progress
from utils.io import iter_jsonl, read_json, replacing, write_json, write_jsonl
from utils.paths import BUILD_ROOT

ENGLISH_DIR = BUILD_ROOT / "forecast_news_english"   # per month, P(English) of its long-enough articles

# Used when ``news`` of the config does not set them.
DEFAULT_OPTIONS = {
    "english_min_prob": 0.8,     # fastText P(English)
    "min_words": 50,             # shorter articles (stubs, captions, paywalls) never enter
    "per_case_per_month": 100,   # best articles a case keeps per month of its days
    "score_words": 400,          # words of the content scored with BM25 (after the title)
}
WORKERS = 4   # months searched at once (news.workers)
QUESTION_WEIGHT = 3   # times the question is in the query (BM25 counts a repeated word again)
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")   # an HTML tag; not the "<5%" of a threshold


def options(cfg: dict) -> dict:
    """The options of ``news`` in a resolved config, over DEFAULT_OPTIONS."""
    news = cfg.get("news") or {}
    return {k: news.get(k, v) for k, v in DEFAULT_OPTIONS.items()}


# ── the usable articles ──────────────────────────────────────────────────────
def month_bounds(month: str) -> tuple[str, str]:
    y, m = map(int, month.split("-"))
    return f"{month}-01", f"{month}-{monthrange(y, m)[1]:02d}"


def days_of(month: str, local_days: list[str]) -> list[str]:
    return [d for d in local_days if d[:7] == month]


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
    with replacing(path) as tmp, open(tmp, "wb") as f:   # the jobs of two datasets can be at the same month
        np.savez(f, made_of=made_of, probs=np.array(probs, dtype=np.float64))
    return probs


def usable(month: str, opts: dict) -> tuple[list[tuple[str, Doc]], dict]:
    """([(the day it is available, the article)], the counts) of a month's downloaded days."""
    days, articles, n_all = days_of(month, forecast_news.local_days()), [], 0
    bar = console.step_bar(len(days), f"{month}: reading days", unit="day")
    for day in days:
        for doc in forecast_news.iter_day(day):
            n_all += 1
            if len(doc.text.split()) >= opts["min_words"]:
                articles.append((doc.available or day, doc))
        bar.note = f"{n_all:,} articles, {len(articles):,} long enough"
        bar.update()
    bar.close()
    probs = english_probs(month, days, opts["min_words"], articles)
    english = [a for a, p in zip(articles, probs) if p >= opts["english_min_prob"]]
    return english, {"articles": n_all, "long_enough": len(articles), "english": len(english)}


def row_of(doc: Doc, day: str) -> dict:
    """An article as a row of the pool."""
    return {"id": doc.doc_id, "title": doc.title, "content": doc.text, "date": day, "url": doc.url,
            "part": "forecast_news", "available_by_design": False}


# ── the search ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CaseWindow:
    case_id: str
    query: str
    start: str   # the first day searched (YYYY-MM-DD)
    end: str     # the last one


def first_paragraph(text: str) -> str:
    """The first line with words. OpenForesight's criteria are an HTML list: its first item, without the tags."""
    lines = (" ".join(_TAG.sub(" ", line).split()) for line in (text or "").splitlines())
    return next((line for line in lines if re.search(r"\w", line)), "")


def query_of(case) -> str:
    """What BM25 looks for. The question counts most: long criteria (what a market does in every special case) would
    outweigh its few words, and find articles on their wording instead of its subject. Their first paragraph says what is asked."""
    parts = [case.question] * QUESTION_WEIGHT + [case.background, first_paragraph(case.resolution_criteria)]
    return "\n".join(p.strip() for p in parts if p and p.strip())


def months_needed(windows: list[CaseWindow]) -> list[str]:
    """The months with downloaded days inside at least one window."""
    local = forecast_news.local_days()
    return sorted({d[:7] for w in windows for d in local if w.start <= d <= w.end})


def cases_of_month(windows: list[CaseWindow], month: str) -> list[CaseWindow]:
    first, last = month_bounds(month)
    return [w for w in windows if w.start <= last and w.end >= first]


def signature(w: CaseWindow) -> str:
    """Changes when the query or the days of a case do."""
    return hashlib.sha1(f"{w.start}\t{w.end}\t{w.query}".encode()).hexdigest()[:12]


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


def best_of_month(month: str, articles: list[tuple[str, Doc]], cases: list[CaseWindow], opts: dict,
                  threads: int = 1) -> dict[int, list]:
    """The best articles of each case inside its days: article (its place in ``articles``) -> [[case_id, rank, score], ...]."""
    import numpy as np

    selected: dict[int, list] = {}
    if not articles or not cases:
        return selected
    tokenizer, retriever = bm25_index([scored_text(d.title, d.text, opts["score_words"]) for _, d in articles])
    dates = np.array([day for day, _ in articles])
    groups: dict[tuple[str, str], list[CaseWindow]] = {}
    for w in cases:
        groups.setdefault((w.start, w.end), []).append(w)
    bar = console.step_bar(len(cases), f"{month}: scoring cases", unit="case")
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
    bar.close()
    return selected


def _quiet() -> None:
    progress.QUIET = True   # several months at once: their own lines would interleave


@dataclass(frozen=True)
class Search:
    """The search of one stage: its folder, and the options of ``news`` (``options``)."""

    folder: Path
    opts: dict

    def month_file(self, month: str) -> Path:
        return self.folder / f"{month}.jsonl"

    def stats_file(self, month: str) -> Path:
        return self.folder / f"{month}.stats.json"

    def settings(self, days: list[str]) -> dict:
        """What a month's selection depends on, beside its cases (the date rule decides which articles are inside a window)."""
        return {"options": self.opts, "date_rule": DATE_RULE, "days": days}

    def state(self, windows: list[CaseWindow], month: str, local_days: list[str] | None = None) -> str:
        """``done``, ``more_cases`` (cases are new, changed or gone), ``stale`` (other options or days) or ``missing``."""
        if not (self.month_file(month).is_file() and self.stats_file(month).is_file()):
            return "missing"
        stats, local = read_json(self.stats_file(month)), forecast_news.local_days() if local_days is None else local_days
        if stats.get("settings") != self.settings(days_of(month, local)):
            return "stale"
        return "done" if stats["signatures"] == {w.case_id: signature(w) for w in cases_of_month(windows, month)} else "more_cases"

    def select_month(self, month: str, windows: list[CaseWindow], threads: int = 1) -> dict:
        """Search one month, for the cases it was not searched for yet; writes its rows and stats; returns the stats."""
        t_start = time.time()
        wanted = {w.case_id: signature(w) for w in cases_of_month(windows, month)}
        have = read_json(self.stats_file(month)) if self.state(windows, month) == "more_cases" else {}
        same = {c for c, s in (have.get("signatures") or {}).items() if wanted.get(c) == s}   # these keep their rows
        cases = [w for w in cases_of_month(windows, month) if w.case_id not in same]
        rows: dict[str, dict] = {}   # doc_id -> its row, with the cases that selected it
        for row in iter_jsonl(self.month_file(month)) if same else ():
            row["selected_by"] = [s for s in row["selected_by"] if s[0] in same]
            if row["selected_by"]:
                rows[row["id"]] = row
        stats = {"month": month, "cases": len(wanted), "new_cases": len(cases),
                 "settings": self.settings(days_of(month, forecast_news.local_days())), "signatures": wanted,
                 **{k: have.get(k, 0) for k in ("articles", "long_enough", "english")}}
        console.detail(f"{month}: {len(cases)} cases" + (f" beside the {len(same)} done" if same else ""))
        if cases:   # else only cases are gone: nothing to read
            articles, counts = usable(month, self.opts)
            stats.update(counts)
            for i, chosen in best_of_month(month, articles, cases, self.opts, threads).items():
                day, doc = articles[i]
                row = rows.setdefault(doc.doc_id, row_of(doc, day) | {"selected_by": []})
                row["selected_by"] += chosen
        for row in rows.values():
            row["selected_by"].sort()   # the same file, whichever cases came first
        stats["selected"] = len(rows)
        # the stats go last: a run that stops between the two leaves a month that is done again
        self.stats_file(month).unlink(missing_ok=True)
        write_jsonl(self.month_file(month), sorted(rows.values(), key=lambda r: (r["date"] or "", r["id"])))
        stats["seconds"] = round(time.time() - t_start, 1)
        write_json(self.stats_file(month), stats)
        console.detail(f"{month}: done, {stats['selected']:,} articles [{stats['seconds']:.0f} s]")
        return stats

    def run(self, windows: list[CaseWindow], workers: int = WORKERS) -> dict:
        """Search every month that is not done; the counts."""
        from concurrent.futures import ProcessPoolExecutor, as_completed

        months, local = months_needed(windows), forecast_news.local_days()
        for old in [*self.folder.glob("*.jsonl"), *self.folder.glob("*.stats.json")]:
            if old.name[:7] not in months:   # no case has days in it any more
                old.unlink()
        todo = [m for m in months if self.state(windows, m, local) != "done"]
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
        workers = max(1, min(workers, len(todo), cpus))
        if workers == 1:
            for m in todo:   # in this process, with the month's own bars
                self.select_month(m, windows, threads=cpus)
        else:
            console.detail(f"{len(todo)} of {len(months)} months to search, {workers} at once")
            bar = console.step_bar(len(todo), "months", unit="month")
            with ProcessPoolExecutor(workers, initializer=_quiet) as pool:
                futures = {pool.submit(self.select_month, m, cases_of_month(windows, m), max(1, cpus // workers)): m for m in todo}
                for future in as_completed(futures):
                    future.result()
                    bar.note = f"last {futures[future]}"
                    bar.update()
            bar.close()
        return {"cases": len(windows), "months": len(months), "searched_now": len(todo),
                "articles": sum(read_json(self.stats_file(m))["selected"] for m in months)}

    def files(self, windows: list[CaseWindow]) -> list[Path]:
        """The files of the months these cases need."""
        return [self.month_file(m) for m in months_needed(windows)]
