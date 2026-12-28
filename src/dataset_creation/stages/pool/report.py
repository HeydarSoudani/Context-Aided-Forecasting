"""Stage pool: the lines and the table it prints, and its part of ``--status``."""

from pathlib import Path

from dataset_creation import registry
from dataset_creation.external import forecast_news
from dataset_creation.shared.pool import store
from dataset_creation.stages.pool import build, select
from dataset_creation.windows import Days
from utils import console
from utils.yaml_config import load_config


def options(config: Path) -> dict:
    """``pool`` of the config's defaults (the pool is shared: a dataset only sets ``select``)."""
    return load_config(config, registry.DATASETS[0])["pool"]


def built(manifest: dict, how: str) -> str:
    parts = ", ".join(f"{name} {p['documents']:,}" for name, p in manifest["parts"].items())
    return f"{how}: version {manifest.get('version')}, {manifest['documents']:,} documents ({parts}) in {store.POOL_FILE}"


def coverage(summary: dict) -> str:
    """One dataset's coverage, from its funnel entry."""
    m = summary["metrics"]
    total = m["coverage_total"]
    recall_text = "; ".join(f"{role} {r['found']:,}/{r['in_forecast_news']:,}" + (f" ({r['recall']:.0%})" if r["recall"] is not None else "")
                            for role, r in (m["selection_recall"] or {}).items())
    missing = m["missing_days"]
    return (f"{m['cases_with_coverage']:,}/{summary['cases']['out']:,} cases with documents in their window"
            + (f" (median {total['median']:g}, own {m['coverage_own']['median']:g}, "
               f"selected {m['coverage_selected']['median']:g})" if total else "")
            + (f"; {m['cases_never_wrong_skipped']:,} never wrong, no articles selected" if m["cases_never_wrong_skipped"] else "")
            + f"; {m['documents_without_text']:,} documents without text left out"
            + (f"; {missing['cases_with_missing']:,} cases miss forecast-news days" if missing else "")
            + (f"; own documents in forecast-news selected for their case: {recall_text}" if recall_text else ""))


def table(run) -> None:
    rows = []
    for dataset in run.contexts:
        if dataset in run.failed:
            rows.append([dataset, "FAILED", "", "", ""])
            continue
        m = run.summaries[dataset]["metrics"]
        rows.append([dataset, run.summaries[dataset]["cases"]["out"], m["pool"]["parts"].get(dataset, {}).get("documents", 0),
                     m["cases_with_coverage"], m["cases_with_selection"]])
    console.table(["dataset", "cases", "documents in pool", "cases covered", "cases with selection"], rows)


def status(config: Path, overrides: dict) -> None:
    cfg, days = options(config), Days.of(overrides["pool"])
    external = list(cfg.get("external") or [])
    try:
        opts, windows = select.options(config), select.case_windows(config, days)
    except FileNotFoundError as e:
        print(f"  1 select    {e}")
    else:
        months = select.months_needed(windows)
        local = forecast_news.local_days()
        states = [select.month_state(windows, m, opts, local) for m in months]
        print(f"  1 select    {len(months)} months for {len(windows):,} cases: "
              + ", ".join(f"{states.count(s)} {s}" for s in ("done", "stale", "missing")))
    current = build.is_current(external, days, cfg.get("require_full_selection", True))
    m = store.manifest()
    documents = f"version {m.get('version')}, {m['documents']:,} documents" if m else "not built"
    used = build.users()
    frozen = ("; frozen: used by " + ", ".join(f"{s} ({', '.join(sorted(d))})" for s, d in used.items())) if used else ""
    state = "up to date" if current else ("an input changed, NOT rebuilt (frozen; pool.rebuild: true to rebuild)"
                                          if used else "to rebuild (an input changed)")
    print(f"  2 build     {documents}; {state}{frozen}")
    print("  3 coverage  per dataset:")
