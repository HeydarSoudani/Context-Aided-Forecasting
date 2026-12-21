"""Stage corpus (stage 1): the merged corpus, shared by every dataset, and each case's coverage.
Runs on all datasets at once; needs no internet (stage source downloaded everything).

Three steps:

  1. select     the forecast-news articles that enter the corpus, by topic, time and language,
                one month at a time; only the months not done for the current cases   (select.py)
  2. build      data_build/1_corpus/corpus.jsonl: every dataset's documents with text, then the
                selection; rebuilt only when an input changed (a dataset's source files, a
                month of the selection) or ``corpus.rebuild`` is set                   (build.py)
  3. coverage   per case, the documents the corpus holds in its window, the forecast-news days
                it lacks, its best selected titles, and how many of its own documents that
                forecast-news also holds the selection chose for it        (coverage.py, recall.py)

Everything it writes is shared and sits in data_build/1_corpus/: corpus.jsonl, selected.jsonl and
manifest.json (step build), coverage.jsonl (one row per case of every dataset: {case_id, dataset,
coverage}), funnel.json ({dataset: entry}) and sample.jsonl (``report.sample_size`` cases per
dataset). It writes no cases: it changes none, so the stages after it read the cases of stage
source (``registry.NO_CASES``). A --limit run writes coverage, funnel and sample under
data_build/_limit/1_corpus/; the corpus itself is always the real one.

The selection never uses y, y_hat or causes, and the corpus is frozen before stages reference,
causes and relevance: it has a ``version`` (manifest.json); the later stages record the version they
used, and once one has, step 2 refuses to rebuild unless ``corpus.rebuild`` is set (build.py).
A case's selection is tied to its question and window: when stage source changes the cases, step 1
selects the affected months again and step 2 rebuilds (while the corpus is not frozen).

Options (``defaults.corpus`` in the config): the external corpora, the window, the selection
(``per_case_per_month``, ``background``, ...), ``workers`` (months selected at once),
``require_full_selection`` (false: build from the months done so far, for a pilot), ``rebuild``,
``own_lookup_days`` (the selection recall's forecast-news lookup).

Excludes: none (a case without coverage is counted, not excluded).
Metrics: the corpus's manifest (version, documents and dates per part, duplicates, overlap of the
selections, selection months); this dataset's documents without text; cases with coverage;
quartiles of own, selected, total, after_t1 and missing days; selection recall of the own documents
per role (``recall.py``).
"""

import random
from pathlib import Path

from dataset_creation import registry
from dataset_creation.pipeline import console, funnel
from dataset_creation.pipeline.sample import cut
from dataset_creation.stages.corpus import build, coverage, select
from utils.io import read_json, write_json, write_jsonl
from utils.paths import stage_root
from utils.yaml_config import load_config

STEPS = ("select", "build", "coverage")


def coverage_file(root: Path) -> Path:
    """data_build/1_corpus/coverage.jsonl (``root``: the build root, or the --limit root)."""
    return stage_root("corpus", root) / "coverage.jsonl"


def sample_file(root: Path) -> Path:
    return stage_root("corpus", root) / "sample.jsonl"


def _options(config: Path) -> dict:
    """``corpus`` of the config's defaults (the corpus is shared: a dataset only sets ``select``)."""
    return load_config(config, registry.DATASETS[0])["corpus"]


def run_all(run) -> None:
    steps = console.Steps("corpus", STEPS)
    cfg = _options(run.config)
    external = list(cfg.get("external") or [])
    full = cfg.get("require_full_selection", True)

    def shared(step: str, work) -> bool:
        """A step on the corpus itself: if it fails, no dataset can go on."""
        try:
            console.line("all datasets", work())
            return True
        except Exception as e:
            for ctx in run.active():
                run.failed[ctx.dataset] = f"{step}: {type(e).__name__}: {e}"
            console.line("all datasets", f"FAILED: {type(e).__name__}: {e}")
            return False

    steps.start("select")
    if "forecast_news" not in external:
        console.line("all datasets", "no external corpus in the config: nothing to select")
    elif not shared("select", lambda: select.run(run.config, cfg.get("workers", select.WORKERS))[1]):
        return

    steps.start("build")

    def build_it() -> str:
        if cfg.get("rebuild") or not build.is_current(external, full):
            if not cfg.get("rebuild"):
                build.check_not_frozen()
            m = build.build(external, run.config, require_full_selection=full)
            how = "built"
        else:
            m, how = read_json(build.MANIFEST_FILE), "up to date"
        parts = ", ".join(f"{name} {p['documents']:,}" for name, p in m["parts"].items())
        return f"{how}: version {m.get('version')}, {m['documents']:,} documents ({parts}) in {build.CORPUS_FILE}"
    if not shared("build", build_it):
        return
    manifest = read_json(build.MANIFEST_FILE)

    steps.start("coverage")
    rows: dict[str, list[dict]] = {}
    picked: dict[str, list[dict]] = {}

    def coverage_one(ctx) -> str:
        rows[ctx.dataset], result, cases = coverage.run(ctx, manifest)
        s = run.summaries[ctx.dataset] = funnel.make_entry(ctx.stage, result, ctx.cfg.get(ctx.stage, {}),
                                                           ctx.input_file(), ctx.limit)
        report = ctx.cfg.get("report") or {}
        rng = random.Random(report.get("seed", 0))
        picked[ctx.dataset] = [cut(coverage.sample_view(c))
                               for c in rng.sample(cases, min(report.get("sample_size", 50), len(cases)))]
        m = s["metrics"]
        total = m["coverage_total"]
        recall_text = "; ".join(f"{role} {r['found']:,}/{r['in_forecast_news']:,}" + (f" ({r['recall']:.0%})" if r["recall"] is not None else "")
                                for role, r in (m["selection_recall"] or {}).items())
        missing = m["missing_days"]
        return (f"{m['cases_with_coverage']:,}/{s['n_out']:,} cases with documents in their window"
                + (f" (median {total['median']:g}, own {m['coverage_own']['median']:g}, "
                   f"selected {m['coverage_selected']['median']:g})" if total else "")
                + f"; {m['documents_without_text']:,} documents without text left out"
                + (f"; {missing['cases_with_missing']:,} cases miss forecast-news days" if missing else "")
                + (f"; own documents in forecast-news selected for their case: {recall_text}" if recall_text else ""))
    run.each("coverage", coverage_one)
    root = next(iter(run.contexts.values())).paths.root
    # one file each for all datasets; a dataset that failed keeps no rows, entry or sample
    write_jsonl(coverage_file(root), (r for d in run.contexts if d in rows for r in rows[d]))
    write_json(funnel.shared_file("corpus", root), {d: run.summaries[d] for d in run.contexts if d in run.summaries})
    write_jsonl(sample_file(root), (r for d in run.contexts if d in picked for r in picked[d]))
    console.detail(f"coverage, funnel and sample of {len(rows)} datasets -> {stage_root('corpus', root)}")

    console.say("corpus: done" if not run.failed else "corpus: done, with failures")
    table = []
    for dataset in run.contexts:
        if dataset in run.failed:
            table.append([dataset, "FAILED", "", "", ""])
            continue
        m = run.summaries[dataset]["metrics"]
        table.append([dataset, run.summaries[dataset]["n_out"], m["corpus"]["parts"].get(dataset, {}).get("documents", 0),
                      m["cases_with_coverage"], m["cases_with_selection"]])
    console.table(["dataset", "cases", "documents in corpus", "cases covered", "cases with selection"], table)


def status(config: Path) -> None:
    cfg = _options(config)
    external = list(cfg.get("external") or [])
    try:
        opts, windows = select.options(config), select.case_windows(config)
    except FileNotFoundError as e:
        print(f"  {e}")
        return
    months = select.months_needed(windows)
    states = [select.month_state(windows, m, opts) for m in months]
    print(f"  1 select    {len(months)} months for {len(windows):,} cases: "
          + ", ".join(f"{states.count(s)} {s}" for s in ("done", "stale", "missing")))
    current = build.is_current(external, cfg.get("require_full_selection", True))
    m = read_json(build.MANIFEST_FILE) if build.MANIFEST_FILE.is_file() else None
    documents = f"version {m.get('version')}, {m['documents']:,} documents" if m else "not built"
    used = build.users()
    frozen = ("; frozen: used by " + ", ".join(f"{s} ({', '.join(sorted(d))})" for s, d in used.items())) if used else ""
    state = "up to date" if current else ("an input changed, NOT rebuilt (frozen; corpus.rebuild: true to rebuild)"
                                          if used else "to rebuild (an input changed)")
    print(f"  2 build     {documents}; {state}{frozen}")
    print("  3 coverage  per dataset:")
