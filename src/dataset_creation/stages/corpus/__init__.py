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

What the later stages may read of all this: outputs.py. The lines and the table the stage prints, and
its part of ``--status``: report.py.

Excludes: none (a case without coverage is counted, not excluded).
Metrics: the corpus's manifest (version, documents and dates per part, duplicates, overlap of the
selections, selection months); this dataset's documents without text; cases with coverage;
quartiles of own, selected, total, after_t1 and missing days; selection recall of the own documents
per role (``recall.py``).
"""

from dataset_creation.pipeline.sample import cut
from dataset_creation.stages.corpus import build, coverage, outputs, report, select
from dataset_creation.stages.corpus.report import status  # noqa: F401  (``--status``)
from utils import console
from utils.io import write_jsonl

STEPS = ("select", "build", "coverage")


def run_all(run) -> None:
    steps = console.Steps("corpus", STEPS)
    cfg = report.options(run.config)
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
            return report.built(build.build(external, run.config, require_full_selection=full), "built")
        return report.built(outputs.manifest(), "up to date")
    if not shared("build", build_it):
        return
    manifest = outputs.manifest()

    steps.start("coverage")
    rows: dict[str, list[dict]] = {}

    def coverage_one(ctx) -> str:
        rows[ctx.dataset], result, cases = coverage.run(ctx, manifest)
        return report.coverage(run.collect(ctx, result, cases, lambda c: cut(coverage.sample_view(c))))
    run.each("coverage", coverage_one)
    # one file each for all datasets; a dataset that failed keeps no rows, entry or sample
    root = next(iter(run.contexts.values())).paths.root
    write_jsonl(outputs.coverage_file(root), (r for d in run.contexts if d in rows for r in rows[d]))
    run.write_shared(outputs.sample_file(root))
    console.detail(f"coverage, funnel and sample of {len(rows)} datasets -> {outputs.coverage_file(root).parent}")

    console.say("corpus: done" if not run.failed else "corpus: done, with failures")
    report.table(run)
