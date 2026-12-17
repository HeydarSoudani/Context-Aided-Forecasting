"""Stage corpus (stage 1): the merged corpus, one JSONL file shared by every dataset, and each case's coverage.

The corpus (``corpora/store.py``) is data_build/corpus/corpus.jsonl: one row per whole document
(id, title, content, date, url, part, available_by_design); no chunking, no index. It holds
every dataset's documents with text, and the forecast-news articles chosen by topic, time and
language (``corpora/selection.py``; run first, as a Slurm array: scripts/experiments/run_select_forecast_news.sh).

  1. Build: if the corpus is missing, or any input changed since it was built (a dataset's source
     files, a month of the selection), it is rebuilt from scratch, for all datasets at once. So
     ``--dataset all --stage corpus`` builds it once and the other datasets reuse it. A month of
     the selection that is missing, or was selected for other cases, stops the build unless
     ``corpus.require_full_selection`` is false (pilot). ``corpus.rebuild`` forces a rebuild
     (e.g. after a change of the code).
  2. Coverage, per case, in ``case.meta["coverage"]``: its window [T1 - window_before_days, T1];
     ``own``: its own documents in the corpus dated in the window, or available by design;
     ``selected``: the forecast-news documents selected for it dated in the window; ``total``:
     the distinct documents of both; ``after_t1``: both, dated in (T1, T1 + window_after_days].
     T0 is not known yet, so this is an upper bound of a pre-T0 pool.

Excludes: none (a case without coverage is counted, not excluded).
Metrics: the corpus's manifest (documents and dates per part, duplicates, selection months);
this dataset's documents without text; cases with coverage; quartiles of own, selected, total.
"""

from datetime import date, timedelta
from statistics import quantiles

from dataset_creation.corpora import store
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.schema import Case, Doc
from utils.io import iter_jsonl, read_json
from utils.paths import CONFIG_DIR

_rebuilt = False


def _quartiles(values: list[int]) -> dict | None:
    if not values:
        return None
    q = quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {"min": min(values), "q1": q[0], "median": q[1], "q3": q[2], "max": max(values)}


def coverage(case: Case, own: dict[str, Doc], selected: list, before: int, after: int) -> dict:
    t1 = date.fromisoformat(case.t1)
    start, end = (t1 - timedelta(before)).isoformat(), (t1 + timedelta(after)).isoformat()
    own_pre, post = set(), set()
    for doc_id in case.doc_ids():
        doc = own.get(doc_id)
        if doc is None:                       # no text: not in the corpus
            continue
        d = doc.available
        if (d and start <= d <= case.t1) or (not d and doc.available_by_design):
            own_pre.add(doc_id)
        elif d and case.t1 < d <= end:
            post.add(doc_id)
    sel_pre = {i for i, d, _ in selected if d and start <= d <= case.t1}
    post |= {i for i, d, _ in selected if d and case.t1 < d <= end}
    pre = own_pre | sel_pre
    return {"window": [start, case.t1], "own": len(own_pre), "selected": len(sel_pre), "total": len(pre),
            "after_t1": len(post)}


def run(ctx) -> StageResult:
    cfg = ctx.cfg["corpus"]
    external = list(cfg.get("external") or [])
    global _rebuilt
    full = cfg.get("require_full_selection", True)
    if (cfg.get("rebuild") and not _rebuilt) or not store.is_current(external, full):
        _rebuilt = True   # --dataset all: a forced rebuild happens once, for the first dataset
        store.build(external, ctx.config or CONFIG_DIR / "build_dataset.yaml",
                    require_full_selection=full)
    manifest = read_json(store.MANIFEST_FILE)

    cases = ctx.read_input()
    own = {d.doc_id: d for d in (Doc(**r) for r in iter_jsonl(ctx.paths.docs_file("source"))) if d.text.strip()}
    selected = store.selected_for(f"{ctx.dataset}/")
    for case in cases:
        case.meta["coverage"] = (coverage(case, own, selected.get(case.case_id, []),
                                          cfg["window_before_days"], cfg["window_after_days"]) if case.t1 else None)
    ctx.write_output(cases)

    cov = [c.meta["coverage"] for c in cases if c.meta["coverage"]]
    metrics = {
        "corpus": {k: manifest[k] for k in ("documents", "parts", "duplicates", "cases_with_selection")}
        | {"selection_months": len(manifest["selection_months"]),
           "selection_complete": manifest["selection_complete"], "file": str(store.CORPUS_FILE)},
        "documents_without_text": manifest["parts"].get(ctx.dataset, {}).get("skipped_no_text", 0),
        "cases_with_coverage": sum(c["total"] > 0 for c in cov),
        "cases_with_selection": sum(c["selected"] > 0 for c in cov),
        "coverage_own": _quartiles([c["own"] for c in cov]),
        "coverage_selected": _quartiles([c["selected"] for c in cov]),
        "coverage_total": _quartiles([c["total"] for c in cov]),
        "after_t1": _quartiles([c["after_t1"] for c in cov]),
    }
    return ctx.result(cases, cases, metrics=metrics)


def sample_view(case: Case) -> dict:
    return {"case_id": case.case_id, "question": case.question, "t1": case.t1,
            "own_docs": len(case.docs), "coverage": case.meta.get("coverage")}
