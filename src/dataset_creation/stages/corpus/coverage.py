"""Stage corpus, step coverage: how many documents the days of each case have.

Per case, a row of data_build/1_corpus/coverage.jsonl, {case_id, dataset, known, coverage}: ``known`` is the day its outcome became known,
which decided its days (null without one, and for a case that left Task 2, before or here), and coverage, for the days before the outcome
(``before_outcome``: of these stage reference reads the later part, and the corpus of the case is a part) and for what stage
causes reads (``after_outcome``):
  days            the first and the last day
  own             its own documents of these days (or available by design)
  articles        the articles stored for these days, copies counted: which are copies is found when a stage reads them
  missing_days    days of these that our forecast-news download lacks or the repository does not have; null without news

How many documents a case has before its T0, copies once, is in release.jsonl. The cases themselves are not written again. ``run`` returns
the rows of one dataset, its funnel entry and its sample; the stage writes them for all datasets at once (``Run.collect`` and ``write_shared``,
pipeline/runner.py).
"""

from dataset_creation.external import forecast_news
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult, quartiles
from dataset_creation.schema import Case
from dataset_creation.shared.pool import store
from dataset_creation.shared.pool.documents import Pool, open_pool
from dataset_creation.stages.corpus.build import Plan

PARTS = ("before_outcome", "after_outcome")


def of_days(case: Case, pool: Pool, first: str, last: str, outcome: bool, stored: dict[str, int], local_days: set[str]) -> dict:
    days = forecast_news.days_between(first, last) if pool.news else []
    return {"days": [first, last], "own": len(pool.own(case, first, last, outcome=outcome)), "articles": sum(stored.get(d, 0) for d in days),
            "missing_days": sum(d not in local_days for d in days) if pool.news else None}


def run(ctx: StageContext, plan: Plan, manifest: dict, before: dict | None = None) -> tuple[list[dict], StageResult, list[Case]]:
    """(the dataset's rows of coverage.jsonl, its funnel result, its cases with ``meta.coverage`` for the sample).
    ``before``: the metrics of the steps before, for the funnel."""
    cases = plan.cases[ctx.dataset]
    dated, local, pool = [c for c in ctx.eligible(cases) if c.case_id in plan.known], set(forecast_news.local_days()), open_pool(ctx)
    stored = {d: head["counts"]["usable"] for d in plan.news_days(ctx.dataset) if (head := store.head_of(d))}
    for case in dated:
        case.meta["coverage"] = {part: of_days(case, pool, *span, part == "after_outcome", stored, local) for part, span in zip(PARTS, plan.spans(case))}
        case.meta["known"] = plan.known[case.case_id]
    rows = [{"case_id": c.case_id, "dataset": ctx.dataset, "known": c.meta.get("known"), "coverage": c.meta.get("coverage")} for c in cases]
    cov = [c.meta["coverage"] for c in dated]
    missing = [sum(c[x]["missing_days"] for x in PARTS) for c in cov if c["before_outcome"]["missing_days"] is not None]

    def per_case(part: str) -> dict:
        return {"own": quartiles([c[part]["own"] for c in cov]), "articles": quartiles([c[part]["articles"] for c in cov]),
                "documents": quartiles([c[part]["own"] + c[part]["articles"] for c in cov])}
    metrics = {
        **{k: v for k, v in (before or {}).items() if v is not None},
        "pool": {k: manifest[k] for k in ("version", "days", "articles", "news_days")} | manifest["parts"][ctx.dataset],
        "known_before_t1": sum(c.meta["known"] < (c.t1 or "") for c in dated),
        "cases_with_documents": sum(c["before_outcome"]["own"] + c["before_outcome"]["articles"] > 0 for c in cov),
        **{part: per_case(part) for part in PARTS},
        "missing_days": {"cases_with_missing": sum(n > 0 for n in missing), "per_case": quartiles(missing)} if missing else None,
    }
    return rows, ctx.result(cases, cases, metrics=metrics), dated


def sample_view(case: Case) -> dict:
    """What a reader checks: the days and the counts."""
    return {"case_id": case.case_id, "dataset": case.dataset, "question": case.question, "t1": case.t1,
            "known": case.meta["known"], "coverage": case.meta["coverage"]}
