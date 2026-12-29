"""Stage articles: the lines and the table it prints, and its part of ``--status``."""

from pathlib import Path

from dataset_creation.external import forecast_news
from dataset_creation.pipeline import runner
from dataset_creation.pipeline.paths import with_reference
from dataset_creation.shared.pool import store
from dataset_creation.stages.articles import build, contract, texts
from utils import console


def searched(found: dict) -> str:
    return (f"{found['articles']:,} articles on the outcomes of {found['cases']:,} cases, from {found['months']} months"
            f" ({found['searched_now']} searched now)")


def built(manifest: dict, how: str) -> str:
    parts = ", ".join(f"{name} {p['documents']:,}" for name, p in manifest["parts"].items())
    return f"{how}: version {manifest['version']}, {manifest['documents']:,} documents ({parts}) in {store.POOL_FILE}"


def coverage(summary: dict) -> str:
    """One dataset's coverage, from its funnel entry."""
    m = summary["metrics"]
    total, missing = m["documents_before_t0"], m["missing_days"]
    if not total:
        return "no case with a T0"
    return (f"{m['cases_with_documents']:,}/{summary['task2']['out']:,} cases with documents before T0"
            f" (median {total['median']:,.0f}: own {m['own_before_t0']['median']:g}, articles {m['articles_before_t0']['median']:,.0f})"
            f"; on the outcome: median {m['articles_on_the_outcome']['median']:g} articles"
            + (f"; {m['documents_without_text']:,} documents without text left out" if m["documents_without_text"] else "")
            + (f"; {missing['cases_with_missing']:,} cases miss forecast-news days" if missing and missing["cases_with_missing"] else ""))


def table(run) -> None:
    rows = []
    for dataset in run.contexts:
        if dataset in run.failed:
            rows.append([dataset, "FAILED", "", "", "", ""])
            continue
        m = run.summaries[dataset]["metrics"]
        q = m["documents_before_t0"]
        rows.append([dataset, run.summaries[dataset]["task2"]["out"], m["cases_with_documents"],
                     f"{q['min']:,.0f} / {q['median']:,.0f} / {q['max']:,.0f}" if q else "-", m["pool"]["parts"][dataset]["documents"],
                     "-" if (t := m.get("texts")) is None else "off" if not t["enabled"] else "finished" if t["finished"] else "NOT finished"])
    console.table(["dataset", "cases with T0", "with documents", "documents per case (min / median / max)", "own documents in pool", "texts"], rows)


def status(config: Path, overrides: dict) -> None:
    datasets = with_reference()
    if not datasets:
        print("  no dataset has a reference.jsonl: run stage reference first")
        return
    contexts = {d: runner.context(d, "articles", config, overrides=overrides) for d in datasets}
    p = build.plan(contexts)
    have, absent, days = set(forecast_news.local_days()), forecast_news.absent_days(), set().union(*(p.news_days(d) for d in datasets))
    missing = len(days - have - absent)
    print(f"  1 download  {len(days & have):,}/{len(days):,} days present; {len(days & absent)} not in the repository"
          + (f"; {missing} MISSING" if missing else ""))
    for d, ctx in contexts.items():
        if (module := contract.texts(d)) is not None and (cases := p.eligible(d)):
            print(f"  2 texts     {d}: " + module.summary(module.report(cases, list(ctx.read_documents().values()), texts.options(ctx, module))))
    windows, local = p.after_windows(), forecast_news.local_days()
    states = [p.search.state(windows, m, local) for m in build.news_search.months_needed(windows)]
    print(f"  3 search    {len(states)} months for {len(windows):,} cases: "
          + ", ".join(f"{states.count(s)} {s}" for s in ("done", "more_cases", "stale", "missing")))
    m = store.manifest()
    old = build.to_run_again(m["datasets"]) if m else ""
    print("  4 build     " + (f"version {m['version']}, {m['documents']:,} documents; " if m else "not built; ")
          + ("up to date" if build.is_current(p) else "to build: run stage articles")
          + (f"; worked on another version, run again: {old}" if old else ""))
    print("  5 coverage  per dataset:")
