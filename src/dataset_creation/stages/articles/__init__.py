"""Stage articles (stage 1): the merged pool, shared by every dataset, and each case's coverage. It is what the stages
reference, causes and relevance read, not the corpus of a case: that is what relevance judged of it (stage corpus).
Runs on all datasets that have cases (stage questions) at once; needs no internet (stage questions downloaded everything).

Three steps:

  1. select     the forecast-news articles that enter the pool, by topic, time and language,
                one month at a time; only the cases a month was not selected for yet  (select.py)
  2. build      data_build/1_articles/pool.jsonl: every dataset's documents with text, then the
                selection; rebuilt only when an input changed (a dataset's source files, a
                month of the selection)                                              (build.py)
  3. coverage   per case, the documents the pool holds in its window, the forecast-news days
                it lacks, its best selected titles, and how many of its own documents that
                forecast-news also holds the selection chose for it        (coverage.py)

Everything it writes is shared and sits in data_build/1_articles/: pool.jsonl, selected.jsonl and
manifest.json (step build), coverage.jsonl (one row per case of every dataset: {case_id, dataset,
coverage}), funnel.json ({dataset: entry}) and sample.jsonl (``report.sample_size`` cases per
dataset). It writes no cases: it changes none, so the stages after it read the cases of stage
questions (``registry.NO_CASES``). The stage always takes every case (no ``--limit``).

Which articles are selected never depends on y, y_hat or causes (y only decides which cases get any, with
``skip_never_wrong``: ``selects`` of windows.py). The pool has a ``version`` per dataset (manifest.json). Run this stage again after stage
questions has changed cases: it rebuilds, and names the stages that worked on the old version and have to run again
(their LLM calls on unchanged documents come from the cache). An old case keeps its articles when cases are added.
A case's selection is tied to its question and window: when stage questions adds or changes cases, step 1
selects for these cases only, and step 2 rebuilds (build.py). A dataset without cases (stage questions failed for it) is
named in a warning, and the pool is built without it.

Options (``defaults.articles`` in the config): the external corpora, the selection
(``per_case_per_month``, ``english_min_prob``, ...), ``workers`` (months selected at once),
``require_full_selection`` (false: build from the months done so far, for a pilot),
``own_lookup_days`` (the selection recall's forecast-news lookup). The days: --days-before and --days-after
(windows.py); the manifest records them, and a later stage that wants more days stops.

What the later stages may read of all this: shared/pool/. The lines and the table the stage prints, and
its part of ``--status``: report.py.

Excludes: none (a case without coverage is counted, not excluded).
Metrics: the pool's manifest (version, documents and dates per part, duplicates, overlap of the
selections, selection months); this dataset's documents without text; cases with coverage;
quartiles of own, selected, total, after_t1 and missing days; selection recall of the own documents
per role (coverage.py).
"""

from dataset_creation.shared.pool import store
from dataset_creation.pipeline.samples import cut
from dataset_creation.stages.articles import build, coverage, report, select
from dataset_creation.stages.articles.report import status  # noqa: F401  (``--status``)
from dataset_creation.windows import Days
from utils import console
from utils.io import write_jsonl

STEPS = ("select", "build", "coverage")


def run_all(run) -> None:
    steps = console.Steps("articles", STEPS)
    cfg = report.options(run.config)
    external, days = list(cfg.get("external") or []), Days.of(next(iter(run.contexts.values())).cfg["articles"])
    full = cfg.get("require_full_selection", True)

    def shared(step: str, work) -> bool:
        """A step on the pool itself: if it fails, no dataset can go on."""
        try:
            console.line("all datasets", work())
            return True
        except Exception as e:
            for ctx in run.active():
                run.failed[ctx.dataset] = f"{step}: {type(e).__name__}: {e}"
            console.line("all datasets", f"FAILED: {type(e).__name__}: {e}")
            return False

    def select_it() -> str:
        return select.run(run.config, days, cfg.get("workers", select.WORKERS))

    steps.start("select")
    if "forecast_news" not in external:
        console.line("all datasets", "no external corpus in the config: nothing to select")
    elif not shared("select", select_it):
        return

    steps.start("build")

    def build_it() -> str:
        if not build.is_current(external, days, full):
            return report.built(build.build(external, run.config, days, require_full_selection=full), "built")
        return report.built(store.manifest(), "up to date")
    if not shared("build", build_it):
        return
    manifest = store.manifest()
    old = build.to_run_again(manifest["datasets"])
    if old:
        console.line("all datasets", f"worked on another version of the pool, run again: {old}")

    steps.start("coverage")
    rows: dict[str, list[dict]] = {}

    def coverage_one(ctx) -> str:
        rows[ctx.dataset], result, cases = coverage.run(ctx, manifest)
        return report.coverage(run.collect(ctx, result, cases, lambda c: cut(coverage.sample_view(c))))
    run.each("coverage", coverage_one)
    # one file each for all datasets; a dataset that failed keeps no rows, entry or sample
    write_jsonl(store.COVERAGE_FILE, (r for d in run.contexts if d in rows for r in rows[d]))
    run.write_shared(store.SAMPLE_FILE)
    console.detail(f"coverage, funnel and sample of {len(rows)} datasets -> {store.COVERAGE_FILE.parent}")

    console.say("articles: done" if not run.failed else "articles: done, with failures")
    report.table(run)
