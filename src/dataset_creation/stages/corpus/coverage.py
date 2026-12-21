"""Stage corpus, step 3, coverage: what the merged corpus holds for each case.

Per case, a row of data_build/1_corpus/coverage.jsonl, {case_id, dataset, coverage}, where coverage is:
  window           [T1 - window_before_days, T1]: the span of the selected forecast-news articles
  own              its own documents in the corpus dated by T1 (however long before: the dataset
                   gave them to the case; Dr-CiK's T1 can be years after its forecast date), or
                   undated and available by design
  selected         the forecast-news documents selected for it dated in the window
  total            the distinct documents of both
  after_t1         both, dated in (T1, T1 + window_after_days]
  missing_days     days of the window forecast-news should have and our download lacks (they are
                   not in the repository); null for a dataset that selects nothing
  own_recall       per role of its own documents: pre_t1, in_forecast_news, found (``recall.py``)
  top              its best selected documents: [doc_id, date, score, title], best first
T0 is not known yet, so the counts are an upper bound of a pre-T0 pool.

The cases themselves are not written again: they are those of stage source, unchanged, and the
stages after corpus read them there. ``run`` returns the rows of one dataset, its funnel entry and
its sample; the stage writes them for all datasets at once (``stages/corpus/__init__.py``).
A case without coverage is counted, not excluded; an undated case has coverage null.
"""

from datetime import date, timedelta
from statistics import quantiles

from dataset_creation.corpora import forecast_news
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.corpus import build, recall
from utils.io import iter_jsonl


def _quartiles(values: list[int]) -> dict | None:
    if not values:
        return None
    q = quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {"min": min(values), "q1": q[0], "median": q[1], "q3": q[2], "max": max(values)}


def coverage(case: Case, own: dict[str, Doc], selected: list, before: int, after: int,
             local_days: set[str] | None = None) -> dict:
    t1 = date.fromisoformat(case.t1)
    start, end = (t1 - timedelta(before)).isoformat(), (t1 + timedelta(after)).isoformat()
    own_pre, post = set(), set()
    for doc_id in case.doc_ids():
        doc = own.get(doc_id)
        if doc is None or not doc.text.strip():   # no text: not in the corpus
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


def run(ctx: StageContext, manifest: dict) -> tuple[list[dict], StageResult, list[Case]]:
    """(the dataset's rows of coverage.jsonl, its funnel result, its cases with ``meta.coverage`` for the sample)."""
    cfg = ctx.cfg["corpus"]
    cases = ctx.read_input()
    docs = {d.doc_id: d for d in (Doc(**r) for r in iter_jsonl(ctx.inputs.docs_file("source")))}
    selected = build.selected_for(f"{ctx.dataset}/")
    selects = cfg.get("select", True) and "forecast_news" in (cfg.get("external") or [])
    local = set(forecast_news.local_days()) if selects else None
    copies = {}
    if selects:   # every case of the dataset, also in a --limit run (one cache for both)
        everyone = [Case.from_dict(r) for r in iter_jsonl(ctx.input_file())]
        copies = recall.lookup(ctx.dataset, everyone, docs, cfg)
    recalls = []
    for case in cases:
        if not case.t1:
            case.meta["coverage"] = None
            continue
        row = selected.get(case.case_id) or {}
        cov = coverage(case, docs, row.get("docs", []), cfg["window_before_days"], cfg["window_after_days"], local)
        if selects:
            chosen = {i for e in row.get("docs", []) for i in (e[0], *e[3:])}
            cov["own_recall"] = recall.recall(case, docs, copies, chosen, cov["window"][0], cfg)
            recalls.append(cov["own_recall"])
        cov["top"] = row.get("top", [])
        case.meta["coverage"] = cov
    rows = [{"case_id": c.case_id, "dataset": ctx.dataset, "coverage": c.meta["coverage"]} for c in cases]

    cov = [c.meta["coverage"] for c in cases if c.meta["coverage"]]
    metrics = {
        "corpus": {k: manifest.get(k) for k in ("version", "documents", "parts", "duplicates", "cases_with_selection",
                                                 "selection_overlap")}
        | {"selection_months": len(manifest["selection_months"]),
           "selection_complete": manifest["selection_complete"], "file": str(build.CORPUS_FILE)},
        "documents_without_text": manifest["parts"].get(ctx.dataset, {}).get("skipped_no_text", 0),
        "cases_with_coverage": sum(c["total"] > 0 for c in cov),
        "cases_with_selection": sum(c["selected"] > 0 for c in cov),
        "coverage_own": _quartiles([c["own"] for c in cov]),
        "coverage_selected": _quartiles([c["selected"] for c in cov]),
        "coverage_total": _quartiles([c["total"] for c in cov]),
        "after_t1": _quartiles([c["after_t1"] for c in cov]),
        "missing_days": (None if not selects else
                         {"cases_with_missing": sum(c["missing_days"] > 0 for c in cov),
                          "per_case": _quartiles([c["missing_days"] for c in cov])}),
        # how much of the cases' own documents (in forecast-news, reachable) the topic selection chose
        "selection_recall": recall.totals(recalls) if selects else None,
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
