"""Stage corpus: the lines and the table it prints, and its part of ``--status``."""

from pathlib import Path

from dataset_creation.external import forecast_news
from dataset_creation.pipeline import runner
from dataset_creation.pipeline.paths import DatasetPaths, with_cases
from dataset_creation.shared.pool import store
from dataset_creation.shared.search_space import news_index
from dataset_creation.stages.corpus import build, contract, texts
from utils import console


def days(plan: "build.Plan", dataset: str) -> str:
    """One dataset's days."""
    cases, wanted = plan.dated(dataset), sorted(plan.news_days(dataset))
    early = sum(plan.known[c.case_id] < (c.t1 or "") for c in cases)
    return (f"{len(cases):,} cases" + (f", the outcome of {early:,} known before T1" if early else "")
            + (f"; {len(wanted):,} days ({wanted[0]} .. {wanted[-1]})" if wanted else "; no news"))


def stored(filled: dict) -> str:
    return f"{filled['days']:,} days ({filled['read_now']:,} read now) in {store.NEWS_ROOT}"


def written(manifest: dict) -> str:
    own = ", ".join(f"{name} {p['own_documents']:,}" for name, p in manifest["parts"].items())
    return (f"version {manifest['version']}: {manifest['articles']:,} usable articles of {manifest['news_days']['stored']:,} days; "
            f"own documents: {own}")


def coverage(summary: dict) -> str:
    """One dataset's coverage, from its funnel entry."""
    m = summary["metrics"]
    before, after, missing = m["before_outcome"], m["after_outcome"], m["missing_days"]
    if not before["documents"]:
        return "no case on the way to Task 2"
    return (f"{m['cases_with_documents']:,}/{summary['task2']['out']:,} cases with documents before the outcome"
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
        q = m["before_outcome"]["documents"]
        rows.append([dataset, run.summaries[dataset]["task2"]["out"], m["cases_with_documents"],
                     f"{q['min']:,.0f} / {q['median']:,.0f} / {q['max']:,.0f}" if q else "-", m["pool"]["own_documents"],
                     "-" if (t := m.get("texts")) is None else "off" if not t["enabled"] else "finished" if t["finished"] else "NOT finished"])
    console.table(["dataset", "cases", "with documents", "documents before the outcome (min / median / max)", "own documents", "texts"], rows)


def status(config: Path, overrides: dict) -> None:
    datasets = [d for d in with_cases() if DatasetPaths(d).stage_file("questions").is_file()]
    if not datasets:
        print("  no dataset has cases: run stage questions first")
        return
    contexts = {d: runner.context(d, "corpus", config, overrides=overrides) for d in datasets}
    p = build.plan(contexts)
    have, absent, days = set(forecast_news.local_days()), forecast_news.absent_days(), set().union(*(p.news_days(d) for d in datasets))
    missing = len(days - have - absent)
    print(f"  collect  2 download  {len(days & have):,}/{len(days):,} days present; {len(days & absent)} not in the repository"
          + (f"; {missing} MISSING" if missing else ""))
    wanted = sorted(days & have)
    stored = sum(store.stored(d, build.news.settings(p.opts)) for d in wanted)
    m = store.manifest()
    old = build.to_run_again(m["datasets"]) if m else ""
    print(f"           3 store     {stored:,}/{len(wanted):,} days stored")
    for d, ctx in contexts.items():
        if (module := contract.texts(d)) is not None and (cases := texts.to_fetch(p, d, docs := ctx.read_documents())):
            print(f"           4 texts     {d}: " + module.summary(module.report(cases, list(docs.values()), texts.options(ctx, module))))
    print("           5 coverage  " + (f"version {m['version']}, {m['articles']:,} articles" if m else "no manifest: run step collect")
          + (f"; worked on another version, run again: {old}" if old else ""))
    in_store = len(news_index.stored_days())   # also days of earlier runs
    print(f"  index    {in_store - len(news_index.to_index()):,}/{in_store:,} stored days in the index")
    print("  collect, per dataset:")
