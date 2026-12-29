"""Stage articles (stage 2): the articles of the cases that have a T0, in one pool shared by every dataset, and each case's
coverage. Runs on all datasets stage reference has worked on at once; needs no internet (stage questions downloaded everything).

For a case, by the days of windows.py:
  before T0      every usable article of the days T0 - days_before .. T0 - buffer_days, and its own documents of these
                 days. By date only: a topic filter would leave out what is not worded like the question, and the causes nobody
                 thought of are of that kind. This is the corpus of the case, before the stages after look at it
  the outcome    the articles from the day the outcome was known to days_after later, chosen by topic (the question). Only stage
                 causes reads them; they are no part of the corpus

Usable: English, and at least ``news.min_words`` words (external/news_search.py). A dataset without news (``news.use: false``:
Dr-CiK, whose world is synthetic) has its own documents only, so its corpora are much smaller: read results per dataset.

Three steps:

  1. search     the articles on the outcome, by topic                              (external/news_search.py)
  2. build      pool.jsonl: every document once, however many cases have it, with its group of copies; rebuilt
                only when something it is made of changed                           (build.py)
  3. coverage   per case, what the pool holds for it, and the forecast-news days that are missing    (coverage.py)

Everything it writes is shared and sits in data_build/2_articles/: the files of shared/pool/store.py, after_outcome/ (step
search) and funnel.json ({dataset: entry}). It writes no cases: it changes none, so the stages after it read the cases as stage
reference left them (``registry.NO_CASES``). The stage always takes every case with a T0 (no ``--limit``).

Which articles a case has never depends on y, y_hat or causes (T0 and the day the outcome was known are the days, no topic).
The pool has a ``version`` per dataset (manifest.json). Run this stage again after stage reference: it rebuilds, and names the
stages that worked on the old version and have to run again (their LLM calls on unchanged documents come from the cache).

Options: ``news`` of the config (what is usable, the search, ``workers``; the same for all datasets, but for ``use``),
``relevance.buffer_days``. The days: --days-before and --days-after; the manifest records them, and a later stage that wants
more days stops. The lines and the table the stage prints, and its part of ``--status``: report.py.

Excludes: none (a case without documents is counted, not excluded).
Metrics: the pool's manifest (version, documents and dates per part, copies); cases with documents; quartiles of the own
documents, the articles and the days missing before T0, and of the articles on the outcome.
"""

from dataset_creation.pipeline.samples import cut
from dataset_creation.shared.pool import store
from dataset_creation.stages.articles import build, coverage, report
from dataset_creation.stages.articles.report import status  # noqa: F401  (``--status``)
from utils import console
from utils.io import write_jsonl

STEPS = ("search", "build", "coverage")


def run_all(run) -> None:
    steps = console.Steps("articles", STEPS)
    plan = build.plan(run.contexts)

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

    steps.start("search")
    if not shared("search", lambda: report.searched(plan.search.run(plan.after_windows(), plan.workers))):
        return

    steps.start("build")
    if not shared("build", lambda: report.built(store.manifest(), "up to date") if build.is_current(plan)
                  else report.built(build.build(plan), "built")):
        return
    manifest = store.manifest()
    old = build.to_run_again(manifest["datasets"])
    if old:
        console.line("all datasets", f"worked on another version of the pool, run again: {old}")

    steps.start("coverage")
    rows: dict[str, list[dict]] = {}

    def coverage_one(ctx) -> str:
        rows[ctx.dataset], result, cases = coverage.run(ctx, plan.cases[ctx.dataset], manifest)
        return report.coverage(run.collect(ctx, result, cases, lambda c: cut(coverage.sample_view(c))))
    run.each("coverage", coverage_one)
    # one file each for all datasets; a dataset that failed keeps no rows, entry or sample
    write_jsonl(store.COVERAGE_FILE, (r for d in run.contexts if d in rows for r in rows[d]))
    run.write_shared(store.SAMPLE_FILE)
    console.detail(f"coverage, funnel and sample of {len(rows)} datasets -> {store.COVERAGE_FILE.parent}")

    console.say("articles: done" if not run.failed else "articles: done, with failures")
    report.table(run)
