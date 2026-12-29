"""Stage articles, step build: the pool, one JSONL file with one row per document, and what each case has of it.

    data_build/2_articles/pool.jsonl       the documents, whole
    data_build/2_articles/index.jsonl      per document: [id, day, place, length, part, group of copies, title]
    data_build/2_articles/selected.jsonl   per case: {case_id, before: [first day, last day] of its corpus (null: no news),
                                           docs: [[doc_id, day, score], ...] the articles on its outcome}
    data_build/2_articles/excluded.jsonl   per case that left Task 2 here: {case_id, reason} (``mark_outside``)
    data_build/2_articles/manifest.json    counts per part, copies, what it was made of (``made_of``) and the days
                                           (windows.py), the pool's ``version``, and per dataset (``datasets``) the ``version``
                                           of its part and the ``cases`` it was built for (pipeline/funnel.py ``cases_signature``)

A row of pool.jsonl:
    id                    "<part>/<local id>" (the ids the cases refer to)
    title, content        content = the whole text
    date                  availability date = max(published, crawled), a publication date after the crawl
                          date ignored (schema.Doc.available); null when undated
    url
    part                  the dataset, or "forecast_news"
    available_by_design   undated, but the dataset declares it available at forecast time (Dr-CiK)

What is in it: the own documents with text (also recovered by step texts) of the cases on the way to Task 2; every usable article of a day that is before
the T0 of any of these cases (the union of their days); the articles on their outcomes (step search). A case is not listed with
the articles of its corpus: its first and last day say which they are (shared/pool/documents.py, ``Pool.before``).

Copies stay in the pool and share a ``group`` (the id of the first of them): same normalised URL, same normalised text of at
least 50 words or, among the articles of one month, same title and nearly the same text (shared/text.py ``same_text``). Which of
them a case reads is decided per case: its own, else the earliest of its days, and none when one is its outcome document.

One month is in memory at a time. ``is_current`` says whether anything the pool is made of changed since.

Version. A dataset's version is one of its part of the pool: its documents, the days of its cases with what is in them, and
the articles on their outcomes. The stages after articles, except human, record the version of their dataset in their funnel
(``pipeline/funnel.py``). A build that changes it makes them stale: ``to_run_again`` names them.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from dataset_creation.external import forecast_news, news_search
from dataset_creation.external.lookup import text_key, url_key
from dataset_creation.external.news_search import CaseWindow, Search
from dataset_creation.pipeline.funnel import cases_signature, uses_pool
from dataset_creation.pipeline.paths import POOL_ROOT, STAGES, DatasetPaths, outside_news_file, stage_root
from dataset_creation.schema import DATE_RULE, Case, Doc
from dataset_creation.shared.pool.store import INDEX_FILE, MANIFEST_FILE, NEWS, POOL_FILE, SELECTED_FILE, index_row
from dataset_creation.shared.text import same_text, title_key
from dataset_creation.windows import Days, before_t0
from utils import console
from utils.io import file_signature, iter_jsonl, read_json, replacing, write_json, write_jsonl

SEARCH_DIR = POOL_ROOT / "after_outcome"
OUTSIDE = "articles/outside_news"   # ``task2_excluded`` of a case forecast-news cannot serve
FORMAT = 2   # of the files; another one: built again


@dataclass
class Plan:
    """What the pool is to hold."""

    cases: dict[str, list[Case]]              # dataset -> every case read
    news: dict[str, bool]                     # dataset -> has it news?
    days: Days
    buffer: int
    search: Search
    workers: int

    def eligible(self, dataset: str) -> list[Case]:
        return [c for c in self.cases[dataset] if c.task2_excluded is None]

    def before(self, dataset: str) -> dict[str, tuple[str, str]]:
        """case_id -> the first and the last day of its corpus; none for a dataset without news."""
        return {c.case_id: before_t0(c.t0, self.days.before, self.buffer) for c in self.eligible(dataset)} if self.news[dataset] else {}

    def before_days(self, dataset: str) -> set[str]:
        return {d for span in set(self.before(dataset).values()) for d in forecast_news.days_between(*span)}

    def news_days(self, dataset: str) -> set[str]:
        """The forecast-news days of its cases: before T0, and after the outcome was known. None for a dataset without news."""
        spans = {self.days.after_outcome(c.meta["reference"]["known"]) for c in self.eligible(dataset)} if self.news[dataset] else set()
        return self.before_days(dataset) | {d for span in spans for d in forecast_news.days_between(*span)}

    def mark_outside(self) -> dict[str, int]:
        """Marks the cases forecast-news cannot serve: the repository has no day at all of those of the corpus, or none of those
        after the outcome was known. A day that was not downloaded yet does not count. Returns dataset -> how many."""
        absent, out = forecast_news.absent_days(), Counter()
        for dataset in self.cases:
            for c in self.eligible(dataset) if self.news[dataset] else ():
                spans = before_t0(c.t0, self.days.before, self.buffer), self.days.after_outcome(c.meta["reference"]["known"])
                if any(all(d in absent for d in forecast_news.days_between(*span)) for span in spans):
                    c.task2_excluded = OUTSIDE
            out[dataset] = len(self.outside(dataset))
        return dict(out)

    def outside(self, dataset: str) -> list[str]:
        return [c.case_id for c in self.cases[dataset] if c.task2_excluded == OUTSIDE]

    def after_windows(self) -> list[CaseWindow]:
        return [CaseWindow(c.case_id, news_search.query_of(c), *self.days.after_outcome(c.meta["reference"]["known"]))
                for d in self.cases if self.news[d] for c in self.eligible(d)]


def plan(contexts: dict) -> Plan:
    """``contexts``: dataset -> its ``StageContext``. The days and the options of ``news`` are the same for all."""
    cfg = next(iter(contexts.values())).cfg
    days, buffer = Days.of(cfg["articles"]), int(cfg["relevance"]["buffer_days"])
    if days.before < buffer:
        raise ValueError(f"--days-before {days.before}: must be at least relevance.buffer_days ({buffer})")
    p = Plan({d: ctx.read_input() for d, ctx in contexts.items()}, {d: bool(ctx.cfg["news"].get("use", True)) for d, ctx in contexts.items()},
             days, buffer, Search(SEARCH_DIR, news_search.options(cfg)), int(cfg["news"].get("workers", news_search.WORKERS)))
    p.mark_outside()   # by the days known to be absent; again after the download
    return p


def made_of(p: Plan) -> dict:
    """Everything the pool depends on."""
    wanted, local = set().union(*(p.before_days(d) for d in p.cases)), forecast_news.local_days()
    return {"format": FORMAT, "options": p.search.opts, "date_rule": DATE_RULE, "buffer_days": p.buffer, "news": p.news,
            "cases": {d: cases_signature(DatasetPaths(d)) for d in p.cases},
            "texts": {d: file_signature(DatasetPaths(d).docs_file("articles")) for d in p.cases},
            "outside_news": hashlib.sha1(json.dumps([p.outside(d) for d in p.cases]).encode()).hexdigest()[:12],
            "days": hashlib.sha1(json.dumps([d for d in local if d in wanted]).encode()).hexdigest()[:12],
            "after_outcome": {f.name: file_signature(f) for f in p.search.files(p.after_windows()) if f.is_file()}}


def is_current(p: Plan) -> bool:
    if not all(f.is_file() for f in (POOL_FILE, INDEX_FILE, SELECTED_FILE, MANIFEST_FILE)):
        return False
    m = read_json(MANIFEST_FILE)
    return m.get("days") == p.days.as_dict() and m.get("made_of") == made_of(p)


def to_run_again(datasets: dict[str, dict]) -> str:
    """The stages, with their datasets, that worked on another version of the dataset's part than that of ``datasets`` (the
    manifest's); "" when none did. (A --limit run counts too: its rows are part of the build.)"""
    out = []
    for stage in filter(uses_pool, STAGES):
        old = [f.parent.name for f in sorted(stage_root(stage).glob("*/funnel.json"))
               if (v := read_json(f)["run"].get("pool_version")) and v != (datasets.get(f.parent.name) or {}).get("version")]
        if old:
            out.append(f"{stage} ({', '.join(old)})")
    return "; ".join(out)


class Copies:
    """The group of every document that comes by: the id of the first with the same URL or text."""

    def __init__(self):
        self.of_key: dict[str, str] = {}
        self.counts = Counter()

    def group(self, row: dict, same_title: str | None = None) -> str:
        """``same_title``: the group of an article of the month with its title and text, if there is one."""
        keys = [f"{kind}:{k}" for kind, k in (("url", url_key(row["url"])), ("text", text_key(row["content"]))) if k]
        kind, group = next(((k.split(":", 1)[0], self.of_key[k]) for k in keys if k in self.of_key), (None, None))
        if group is None and same_title:
            kind, group = "title", same_title
        if group:
            self.counts[f"same_{kind}"] += 1
        for k in keys:
            self.of_key.setdefault(k, group or row["id"])
        return group or row["id"]


def dataset_rows(dataset: str, cases: list[Case]):
    """The pool rows of the own documents of ``cases``; None for one without text."""
    wanted, recovered = {i for c in cases for i in c.doc_ids()}, DatasetPaths(dataset).docs_file("articles")
    texts = {r["doc_id"]: r for r in iter_jsonl(recovered)} if recovered.is_file() else {}
    for raw in iter_jsonl(DatasetPaths(dataset).docs_file("questions")):
        doc = Doc(**texts.get(raw["doc_id"], raw))
        if doc.doc_id in wanted:
            yield None if not doc.text.strip() else {
                "id": doc.doc_id, "title": doc.title, "content": doc.text, "date": doc.available,
                "url": doc.url, "part": dataset, "available_by_design": doc.available_by_design}


def month_rows(p: Plan, month: str, before: set[str], after: set[str]):
    """The rows of the articles of a month that are wanted: all of the days ``before``, and those of ``after``, by day."""
    if not any(d[:7] == month for d in before):   # only articles on outcomes: they are in the files of the search
        found = ({k: v for k, v in r.items() if k != "selected_by"} for r in iter_jsonl(p.search.month_file(month)) if r["id"] in after)
    else:
        found = (news_search.row_of(doc, day) for day, doc in news_search.usable(month, p.search.opts)[0]
                 if day in before or doc.doc_id in after)
    return sorted(found, key=lambda r: (r["date"], r["id"]))


def with_groups(rows: list[dict], copies: Copies):
    """(row, group) of the articles of a month."""
    titles = Counter(title_key(r["title"], r["id"]) for r in rows)
    first: dict[str, list[tuple[str, str]]] = {}   # a title several have -> (group, text) of each text it has
    for r in rows:
        title, twin = title_key(r["title"], r["id"]), None
        if titles[title] > 1:
            twin = next((g for g, text in first.get(title, ()) if same_text(text, r["content"])), None)
        group = copies.group(r, twin)
        if titles[title] > 1 and twin is None:
            first.setdefault(title, []).append((group, r["content"]))
        yield r, group


def build(p: Plan) -> dict:
    """Write the files of the pool from scratch; returns the manifest."""
    source = made_of(p)   # before reading, so a file changed meanwhile makes the next run rebuild
    before = {d: p.before_days(d) for d in p.cases}
    all_before = set().union(*before.values())
    chosen: dict[str, list] = {}   # case_id -> the articles on its outcome
    after: dict[str, set[str]] = {}   # month -> their ids
    for path in p.search.files(p.after_windows()):
        for row in iter_jsonl(path):
            after.setdefault(path.stem, set()).add(row["id"])
            for case_id, _, score in row["selected_by"]:
                chosen.setdefault(case_id, []).append([row["id"], row["date"], score])
    local = set(forecast_news.local_days())
    months = sorted({d[:7] for d in all_before & local} | set(after))

    parts: dict[str, dict] = {}
    copies, ids = Copies(), set()
    own_hash: dict[str, list[bytes]] = {}   # dataset -> its documents
    day_hash: dict[str, list[bytes]] = {}   # day -> its articles
    after_hash: dict[str, bytes] = {}       # the articles on outcomes
    all_after = set().union(*after.values()) if after else set()

    def count(row: dict) -> bytes:
        s = parts.setdefault(row["part"], {"documents": 0, "dated": 0, "available_by_design": 0, "date_min": None, "date_max": None})
        s["documents"] += 1
        s["available_by_design"] += row["available_by_design"]
        if d := row["date"]:
            s["dated"] += 1
            s["date_min"], s["date_max"] = min(s["date_min"] or d, d), max(s["date_max"] or d, d)
        return hashlib.sha1("\x1f".join(str(row[k] or "") for k in ("id", "date", "url", "title", "content")).encode()).digest()

    def documents():
        for dataset in p.cases:
            parts[dataset], n = {"documents": 0, "dated": 0, "available_by_design": 0, "date_min": None, "date_max": None}, 0
            own_hash[dataset] = []
            for row in dataset_rows(dataset, p.eligible(dataset)):
                if row is None:
                    n += 1
                    continue
                ids.add(row["id"])
                own_hash[dataset].append(count(row))
                yield row, copies.group(row)
            parts[dataset]["skipped_no_text"] = n
            console.detail(f"{dataset}: {parts[dataset]['documents']:,} documents of its cases, {n:,} without text skipped")
        bar = console.step_bar(len(months), "forecast-news months", unit="month")
        for month in months:
            for row, group in with_groups(month_rows(p, month, all_before, after.get(month, set())), copies):
                if row["id"] in ids:
                    continue
                ids.add(row["id"])
                h = count(row)
                if row["date"] in all_before:
                    day_hash.setdefault(row["date"], []).append(h)
                if row["id"] in all_after:
                    after_hash[row["id"]] = h
                yield row, group
            bar.note = f"{parts.get(NEWS, {}).get('documents', 0):,} articles"
            bar.update()
        bar.close()

    MANIFEST_FILE.unlink(missing_ok=True)   # the files below belong together: without it the pool is not built
    offset = 0
    with replacing(POOL_FILE) as pool_tmp, replacing(INDEX_FILE) as index_tmp, open(pool_tmp, "wb") as pool, open(index_tmp, "w", encoding="utf-8") as index:
        for row, group in documents():
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            pool.write(line)
            index.write(json.dumps(index_row(row, offset, len(line), group), ensure_ascii=False) + "\n")
            offset += len(line)

    spans = {c: s for d in p.cases for c, s in p.before(d).items()}
    rows = {c.case_id: {"case_id": c.case_id, "before": spans.get(c.case_id), "docs": sorted(chosen.get(c.case_id, []), key=lambda x: (x[1], x[0]))}
            for d in p.cases for c in p.eligible(d)}
    write_jsonl(SELECTED_FILE, rows.values())
    write_jsonl(outside_news_file(), ({"case_id": i, "reason": OUTSIDE} for d in p.cases for i in p.outside(d)))

    def version_of(dataset: str) -> str:
        h = hashlib.sha1(b"".join(sorted(own_hash[dataset])))
        for day in sorted(before[dataset]):
            h.update(day.encode() + b"".join(sorted(day_hash.get(day, []))))
        for c in p.eligible(dataset):
            h.update(json.dumps(rows[c.case_id]).encode() + b"".join(after_hash[i] for i, *_ in rows[c.case_id]["docs"]))
        return h.hexdigest()[:12]
    versions = {d: version_of(d) for d in p.cases}
    manifest = {"version": hashlib.sha1("".join(versions[d] for d in sorted(versions)).encode()).hexdigest()[:12],
                "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "days": p.days.as_dict(),
                "datasets": {d: {"version": versions[d], "cases": source["cases"][d]} for d in p.cases},
                "documents": len(ids), "parts": parts, "copies": dict(copies.counts), "months": len(months),
                "days_before_t0": {"wanted": len(all_before), "present": len(all_before & local)}, "made_of": source}
    write_json(MANIFEST_FILE, manifest)
    return manifest
