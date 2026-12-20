"""Stage corpus (stage 1): the merged corpus, shared by every dataset, and each case's coverage.
Runs on all datasets at once; needs no internet (stage source downloaded everything).

Three steps:

  1. select     the forecast-news articles that enter the corpus, by topic, time and language,
                one month at a time; only the months not done for the current cases   (select.py)
  2. build      data_build/1_corpus/corpus.jsonl: every dataset's documents with text, then the
                selection; rebuilt only when an input changed (a dataset's source files, a
                month of the selection) or ``corpus.rebuild`` is set                   (build.py)
  3. coverage   per case, the documents the corpus holds in its window                 (coverage.py)

The selection never uses y, y_hat or causes, and the corpus is frozen before stages reference,
causes and relevance. A case's selection is tied to its question and window: when stage source
changes the cases, step 1 selects the affected months again and step 2 rebuilds.

Options (``defaults.corpus`` in the config): the external corpora, the window, the selection
(``per_case_per_month``, ``background``, ...), ``workers`` (months selected at once),
``require_full_selection`` (false: build from the months done so far, for a pilot), ``rebuild``.

Excludes: none (a case without coverage is counted, not excluded).
Metrics: the corpus's manifest (documents and dates per part, duplicates, selection months);
this dataset's documents without text; cases with coverage; quartiles of own, selected, total.
"""

from pathlib import Path

from dataset_creation import registry
from dataset_creation.pipeline import console
from dataset_creation.stages.corpus import build, coverage, select
from utils.io import read_json
from utils.yaml_config import load_config

STEPS = ("select", "build", "coverage")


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
            m = build.build(external, run.config, require_full_selection=full)
            how = "built"
        else:
            m, how = read_json(build.MANIFEST_FILE), "up to date"
        parts = ", ".join(f"{name} {p['documents']:,}" for name, p in m["parts"].items())
        return f"{how}: {m['documents']:,} documents ({parts}) in {build.CORPUS_FILE}"
    if not shared("build", build_it):
        return
    manifest = read_json(build.MANIFEST_FILE)

    steps.start("coverage")

    def coverage_one(ctx) -> str:
        s = run.finish(ctx, coverage.run(ctx, manifest), coverage.sample_view)
        m = s["metrics"]
        total = m["coverage_total"]
        return (f"{m['cases_with_coverage']:,}/{s['n_out']:,} cases with documents in their window"
                + (f" (median {total['median']:g}, own {m['coverage_own']['median']:g}, "
                   f"selected {m['coverage_selected']['median']:g})" if total else "")
                + f"; {m['documents_without_text']:,} documents without text left out")
    run.each("coverage", coverage_one)

    console.say("corpus: done" if not run.failed else "corpus: done, with failures")
    rows = []
    for dataset in run.contexts:
        if dataset in run.failed:
            rows.append([dataset, "FAILED", "", "", ""])
            continue
        m = run.summaries[dataset]["metrics"]
        rows.append([dataset, run.summaries[dataset]["n_out"], m["corpus"]["parts"].get(dataset, {}).get("documents", 0),
                     m["cases_with_coverage"], m["cases_with_selection"]])
    console.table(["dataset", "cases", "documents in corpus", "cases covered", "cases with selection"], rows)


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
    documents = f"{read_json(build.MANIFEST_FILE)['documents']:,} documents" if build.MANIFEST_FILE.is_file() else "not built"
    print(f"  2 build     {documents}; {'up to date' if current else 'to rebuild (an input changed)'}")
    print("  3 coverage  per dataset:")
