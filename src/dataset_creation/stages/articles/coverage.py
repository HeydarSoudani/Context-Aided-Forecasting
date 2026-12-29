"""Stage articles, step coverage: what the pool holds for each case.

Per case, a row of data_build/2_articles/coverage.jsonl, {case_id, dataset, coverage}, where coverage is (null for a case that
left Task 2, before or here):
  before          the first and the last day of its corpus
  own             its own documents of these days (or available by design)
  articles        the articles of these days
  copies          the copies of these that are not counted
  missing_days    days of these that our forecast-news download lacks or the repository does not have; null without news
  after_outcome   the articles on its outcome (for stage causes only)
  top             the best of these by score: [doc_id, day, score, title]

The cases themselves are not written again. ``run`` returns the rows of one dataset, its funnel entry and its sample; the
stage writes them for all datasets at once (``Run.collect`` and ``write_shared``, pipeline/runner.py).
"""

from dataset_creation.external import forecast_news
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult, quartiles
from dataset_creation.pipeline.paths import in_build
from dataset_creation.schema import Case
from dataset_creation.shared.pool import store
from dataset_creation.shared.pool.documents import Pool, open_pool
from dataset_creation.windows import before_t0

TOP = 10


def coverage(case: Case, pool: Pool, days_before: int, buffer: int, local_days: set[str]) -> dict:
    first, last = before_t0(case.t0, days_before, buffer)
    documents, chosen = pool.before(case, first, last), pool.rows[case.case_id]
    best = sorted(chosen, key=lambda r: (-r[2], r[0]))[:TOP]
    return {"before": [first, last], "own": sum(d.source == "own" for d in documents), "articles": sum(d.source == "corpus" for d in documents),
            "copies": sum(len(d.copies) for d in documents),
            "missing_days": sum(d not in local_days for d in forecast_news.days_between(first, last)) if case.case_id in pool.corpus else None,
            "after_outcome": len(chosen), "top": [[i, day, score, pool.index[i].title] for i, day, score in best]}


def run(ctx: StageContext, cases: list[Case], manifest: dict, before: dict | None = None) -> tuple[list[dict], StageResult, list[Case]]:
    """(the dataset's rows of coverage.jsonl, its funnel result, its cases with ``meta.coverage`` for the sample).
    ``before``: the metrics of the steps before, for the funnel."""
    eligible, local = ctx.eligible(cases), set(forecast_news.local_days())
    with open_pool(ctx, eligible) as pool:
        for case in eligible:
            case.meta["coverage"] = coverage(case, pool, int(ctx.cfg["articles"]["days_before"]), int(ctx.cfg["relevance"]["buffer_days"]), local)
    rows = [{"case_id": c.case_id, "dataset": ctx.dataset, "coverage": c.meta.get("coverage")} for c in cases]
    cov = [c.meta["coverage"] for c in eligible]
    missing = [c["missing_days"] for c in cov if c["missing_days"] is not None]
    metrics = {
        **{k: v for k, v in (before or {}).items() if v is not None},
        "pool": {k: manifest[k] for k in ("version", "days", "documents", "parts", "copies", "months")} | {"file": in_build(store.POOL_FILE)},
        "documents_without_text": manifest["parts"][ctx.dataset]["skipped_no_text"],
        "cases_with_documents": sum(c["own"] + c["articles"] > 0 for c in cov),
        "own_before_t0": quartiles([c["own"] for c in cov]),
        "articles_before_t0": quartiles([c["articles"] for c in cov]),
        "documents_before_t0": quartiles([c["own"] + c["articles"] for c in cov]),
        "articles_on_the_outcome": quartiles([c["after_outcome"] for c in cov]),
        "missing_days": {"cases_with_missing": sum(n > 0 for n in missing), "per_case": quartiles(missing)} if missing else None,
    }
    return rows, ctx.result(cases, cases, metrics=metrics), eligible


def sample_view(case: Case) -> dict:
    """What a reader checks: the days, the counts, and whether the articles on the outcome match the question."""
    cov = case.meta["coverage"]
    return {"case_id": case.case_id, "dataset": case.dataset, "question": case.question, "t0": case.t0, "t1": case.t1,
            "known": case.meta["reference"]["known"], "coverage": {k: v for k, v in cov.items() if k != "top"},
            "best_on_the_outcome": [f"{d} {s:g}  {t}" for _, d, s, t in cov["top"]]}
