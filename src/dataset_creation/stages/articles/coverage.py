"""Stage articles, step 3, coverage: what the merged pool holds for each case.

Per case, a row of data_build/1_articles/coverage.jsonl, {case_id, dataset, coverage}, where coverage is:
  window           from the pool's first day for the case (windows.py) to T1: the span of the selected forecast-news articles
  own              its own documents in the pool dated by T1 (however long before: the dataset
                   gave them to the case; Dr-CiK's T1 can be years after its forecast date), or
                   undated and available by design
  selected         the forecast-news documents selected for it dated in the window
  total            the distinct documents of both
  after_t1         both, dated in (T1, T1 + days_after]
  missing_days     days of the window forecast-news should have and our download lacks (they are
                   not in the repository); null for a case that selects nothing
  own_recall       per role of its own documents: pre_t1, in_forecast_news, found (``recall``, below)
  top              its best selected documents: [doc_id, date, score, title], best first
T0 is not known yet, so the counts are an upper bound of a pre-T0 pool.

The cases themselves are not written again: they are those of stage questions, unchanged, and the
stages after articles read them there. ``run`` returns the rows of one dataset, its funnel entry and
its sample; the stage writes them for all datasets at once (``Run.collect`` and ``write_shared``, pipeline/runner.py).
A case without coverage is counted, not excluded; an undated case has coverage null.

Selection recall: how much of a case's own material the topic selection finds.

A case's own documents other than the outcome were collected for its question by the dataset's
authors (WorldReasoner's key events and article pool, ReFoRM's evidence and search results). When
forecast-news holds a copy of one, the topic selection could have chosen it for the case; the share
it did choose says whether selecting by the question's words reaches the material a case needs.
It is counted only over the copies the selection could reach: English (P >= ``english_min_prob``),
at least ``min_words`` words, and dated in the case's window.

``own_copies``: the forecast-news copies of a dataset's documents, found by URL (``external/lookup.py``)
on the downloaded days [date - own_lookup_days, date + own_lookup_days] around each document's date.
Cached in data_build/1_articles/own_in_forecast_news/<dataset>.json until the documents, the downloaded
days, the options or the date rule (``schema.DATE_RULE``) change.

``recall``: per role of the case's documents, ``pre_t1`` (dated in its window), ``in_forecast_news``
(of those, with a copy the selection could reach) and ``found`` (of those, selected for the case).
"""

import hashlib
import json
from collections import defaultdict
from datetime import date, timedelta

from dataset_creation.external import forecast_news, lookup
from dataset_creation.shared.pool import store
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult, quartiles
from dataset_creation.pipeline.paths import POOL_ROOT, in_build
from dataset_creation.schema import DATE_RULE, Case, Doc
from dataset_creation.windows import Days, selects as case_selects
from utils import console
from utils.io import read_json, write_json

CACHE_DIR = POOL_ROOT / "own_in_forecast_news"
SKIP_ROLES = ("outcome",)   # reports the answer: not material to select before it


def coverage(case: Case, own: dict[str, Doc], selected: list, days: Days,
             local_days: set[str] | None = None) -> dict:
    start, end = days.pool(case.t1)
    own_pre, post = set(), set()
    for doc_id in case.doc_ids():
        doc = own.get(doc_id)
        if doc is None or not doc.text.strip():   # no text: not in the pool
            continue
        d = doc.available
        if (d and d <= case.t1) or (not d and doc.available_by_design):   # own: no lower bound
            own_pre.add(doc_id)
        elif d and case.t1 < d <= end:
            post.add(doc_id)
    sel_pre = {e[0] for e in selected if e[1] and start <= e[1] <= case.t1}
    post |= {e[0] for e in selected if e[1] and case.t1 < e[1] <= end}
    pre = own_pre | sel_pre
    missing = (None if local_days is None
               else sum(d not in local_days for d in forecast_news.days_between(start, case.t1)))
    return {"window": [start, case.t1], "own": len(own_pre), "selected": len(sel_pre), "total": len(pre),
            "after_t1": len(post), "missing_days": missing}


def _wanted_docs(cases: list[Case], docs: dict[str, Doc]) -> list[Doc]:
    ids = {r.doc_id for c in cases for r in c.docs if r.role not in SKIP_ROLES}
    return [docs[i] for i in sorted(ids) if i in docs and docs[i].available and docs[i].url]


def own_copies(dataset: str, cases: list[Case], docs: dict[str, Doc], opts: dict) -> dict[str, list]:
    """doc_id -> its forecast-news copies [[fn_id, date, words, P(English)], ...] (only documents with one)."""
    wanted_docs = _wanted_docs(cases, docs)
    local = forecast_news.local_days()
    h = hashlib.sha1(json.dumps([len(local), local[:1], local[-1:], opts["own_lookup_days"], DATE_RULE]).encode())
    for d in wanted_docs:
        h.update(f"{d.doc_id}\t{d.url}\t{d.available}\n".encode())
    signature = h.hexdigest()
    cache = CACHE_DIR / f"{dataset}.json"
    if cache.is_file() and (old := read_json(cache)).get("signature") == signature:
        return old["copies"]

    have, n = set(local), opts["own_lookup_days"]
    wanted: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for d in wanted_docs:
        keys, day0 = lookup.keys_of(d.url), date.fromisoformat(d.available)
        for k in range(-n, n + 1):
            day = (day0 + timedelta(k)).isoformat()
            if day in have:
                for key in keys:
                    wanted[day][key].append(d.doc_id)
    console.detail(f"{dataset}: forecast-news lookup of {len(wanted_docs):,} documents, {len(wanted):,} days")
    found: dict[str, dict[str, tuple]] = defaultdict(dict)   # doc_id -> fn_id -> (date, words, text)

    def on_match(doc_id: str, row: dict, day: str) -> None:
        fd = forecast_news.doc_of(row, day)
        found[doc_id][fd.doc_id] = (fd.available or day, len(fd.text.split()), f"{fd.title} {fd.text}")

    lookup.scan(wanted, on_match, f"{dataset}: forecast-news lookup",
                    lambda: f"{len(found):,} documents with a copy", columns=forecast_news.COLUMNS)
    copies: dict[str, list] = {}
    if found:
        from dataset_creation.external import language

        flat = [(doc_id, fn_id, v) for doc_id, by_fn in found.items() for fn_id, v in by_fn.items()]
        probs = language.english_prob([v[2] for _, _, v in flat])
        for (doc_id, fn_id, (day, words, _)), p in zip(flat, probs):
            copies.setdefault(doc_id, []).append([fn_id, day, words, round(p, 3)])
    write_json(cache, {"signature": signature, "documents_looked_up": len(wanted_docs), "copies": copies})
    return copies


def recall(case: Case, docs: dict[str, Doc], copies: dict[str, list], chosen: set[str], start: str, opts: dict) -> dict:
    """{role: {pre_t1, in_forecast_news, found}} of the case's own documents (outcome left out)."""
    out: dict[str, dict[str, int]] = {}
    for ref in case.docs:
        doc = docs.get(ref.doc_id)
        if ref.role in SKIP_ROLES or doc is None or not doc.available or not start <= doc.available <= case.t1:
            continue
        r = out.setdefault(ref.role, {"pre_t1": 0, "in_forecast_news": 0, "found": 0})
        r["pre_t1"] += 1
        reachable = [fn_id for fn_id, day, words, p in copies.get(ref.doc_id, ())
                     if start <= day <= case.t1 and words >= opts["min_words"] and p >= opts["english_min_prob"]]
        if reachable:
            r["in_forecast_news"] += 1
            r["found"] += ref.doc_id in chosen or any(i in chosen for i in reachable)
    return out


def recall_totals(per_case: list[dict]) -> dict:
    """The funnel's summary: per role, the sums and found / in_forecast_news."""
    out: dict[str, dict] = {}
    for rec in per_case:
        for role, r in rec.items():
            t = out.setdefault(role, {"pre_t1": 0, "in_forecast_news": 0, "found": 0, "cases": 0})
            for k in ("pre_t1", "in_forecast_news", "found"):
                t[k] += r[k]
            t["cases"] += r["in_forecast_news"] > 0
    for t in out.values():
        t["recall"] = round(t["found"] / t["in_forecast_news"], 3) if t["in_forecast_news"] else None
    return out


def run(ctx: StageContext, manifest: dict) -> tuple[list[dict], StageResult, list[Case]]:
    """(the dataset's rows of coverage.jsonl, its funnel result, its cases with ``meta.coverage`` for the sample)."""
    cfg = ctx.cfg["articles"]
    cases = ctx.read_input()
    docs = ctx.read_documents()
    selected = store.selected_for(f"{ctx.dataset}/")
    selects = cfg.get("select", True) and "forecast_news" in (cfg.get("external") or [])
    local = set(forecast_news.local_days()) if selects else None
    copies = {}
    if selects:
        copies = own_copies(ctx.dataset, cases, docs, cfg)
    recalls = []
    for case in cases:
        if not case.t1:
            case.meta["coverage"] = None
            continue
        row = selected.get(case.case_id) or {}
        own_selection = selects and case_selects(cfg, case.meta)
        cov = coverage(case, docs, row.get("docs", []), Days.of(cfg), local if own_selection else None)
        if own_selection:
            chosen = {i for e in row.get("docs", []) for i in (e[0], *e[3:])}
            cov["own_recall"] = recall(case, docs, copies, chosen, cov["window"][0], cfg)
            recalls.append(cov["own_recall"])
        cov["top"] = row.get("top", [])
        case.meta["coverage"] = cov
    rows = [{"case_id": c.case_id, "dataset": ctx.dataset, "coverage": c.meta["coverage"]} for c in cases]

    cov = [c.meta["coverage"] for c in cases if c.meta["coverage"]]
    missing = [c["missing_days"] for c in cov if c["missing_days"] is not None]
    metrics = {
        "pool": {k: manifest.get(k) for k in ("version", "days", "documents", "parts", "duplicates", "cases_with_selection",
                                                 "selection_overlap")}
        | {"selection_months": len(manifest["selection_months"]),
           "selection_complete": manifest["selection_complete"], "file": in_build(store.POOL_FILE)},
        "documents_without_text": manifest["parts"].get(ctx.dataset, {}).get("skipped_no_text", 0),
        "cases_with_coverage": sum(c["total"] > 0 for c in cov),
        "cases_with_selection": sum(c["selected"] > 0 for c in cov),
        "cases_never_wrong_skipped": sum(not case_selects(cfg, c.meta) for c in cases) if selects else None,
        "coverage_own": quartiles([c["own"] for c in cov]),
        "coverage_selected": quartiles([c["selected"] for c in cov]),
        "coverage_total": quartiles([c["total"] for c in cov]),
        "after_t1": quartiles([c["after_t1"] for c in cov]),
        "missing_days": (None if not selects else
                         {"cases_with_missing": sum(n > 0 for n in missing), "per_case": quartiles(missing)}),
        # how much of the cases' own documents (in forecast-news, reachable) the topic selection chose
        "selection_recall": recall_totals(recalls) if selects else None,
        "own_in_forecast_news": {"documents_with_copy": len(copies)} if selects else None,
    }
    return rows, ctx.result(cases, cases, metrics=metrics), cases


def sample_view(case: Case) -> dict:
    """What a reader checks: does the selection match the question?"""
    cov = case.meta.get("coverage") or {}
    return {"case_id": case.case_id, "dataset": case.dataset, "question": case.question, "t1": case.t1,
            "own_docs": len(case.docs),
            "coverage": {k: v for k, v in cov.items() if k != "top"},
            "top_selected": [f"{d} {s:g}  {t}" for _, d, s, t in cov.get("top", [])]}
