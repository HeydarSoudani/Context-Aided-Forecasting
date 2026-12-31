"""Stage articles: the lines and the table it prints, and its part of ``--status``."""

from pathlib import Path

from dataset_creation.external import forecast_news
from dataset_creation.pipeline import runner
from dataset_creation.pipeline.paths import with_reference
from dataset_creation.shared.pool import store
from dataset_creation.stages.articles import build, contract, texts
from utils import console


def built(manifest: dict, filled: dict) -> str:
    own = ", ".join(f"{name} {p['own_documents']:,}" for name, p in manifest["parts"].items())
    return (f"version {manifest['version']}: {manifest['articles']:,} usable articles of {filled['days']:,} days ({filled['read_now']:,} read now) "
            f"in {store.NEWS_ROOT}; own documents: {own}")


def coverage(summary: dict) -> str:
    """One dataset's coverage, from its funnel entry."""
    m = summary["metrics"]
    before, after, missing = m["before_t0"], m["after_outcome"], m["missing_days"]
    if not before["documents"]:
        return "no case with a T0"
    return (f"{m['cases_with_documents']:,}/{summary['task2']['out']:,} cases with documents before T0"
            f" (median {before['documents']['median']:,.0f}: own {before['own']['median']:g}, articles {before['articles']['median']:,.0f})"
            f"; after the outcome: median {after['documents']['median']:,.0f}"
            + (f"; {m['pool']['without_text']:,} documents without text left out" if m["pool"]["without_text"] else "")
            + (f"; {missing['cases_with_missing']:,} cases miss forecast-news days" if missing and missing["cases_with_missing"] else ""))


def table(run) -> None:
    rows = []
    for dataset in run.contexts:
        if dataset in run.failed:
            rows.append([dataset, "FAILED", "", "", "", ""])
            continue
        m = run.summaries[dataset]["metrics"]
        q = m["before_t0"]["documents"]
        rows.append([dataset, run.summaries[dataset]["task2"]["out"], m["cases_with_documents"],
                     f"{q['min']:,.0f} / {q['median']:,.0f} / {q['max']:,.0f}" if q else "-", m["pool"]["own_documents"],
                     "-" if (t := m.get("texts")) is None else "off" if not t["enabled"] else "finished" if t["finished"] else "NOT finished"])
    console.table(["dataset", "cases with T0", "with documents", "documents per case (min / median / max)", "own documents", "texts"], rows)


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
    wanted = sorted(days & have)
    stored = sum(store.stored(d, build.news.settings(p.opts)) for d in wanted)
    m = store.manifest()
    old = build.to_run_again(m["datasets"]) if m else ""
    print(f"  3 build     {stored:,}/{len(wanted):,} days stored; " + (f"version {m['version']}, {m['articles']:,} articles" if m else "not built: run stage articles")
          + (f"; worked on another version, run again: {old}" if old else ""))
    print("  4 coverage  per dataset:")
