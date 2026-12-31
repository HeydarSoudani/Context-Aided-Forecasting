"""Stage articles (stage 2): the articles the stages causes and relevance read of the cases that have a T0, stored once for every
dataset, and how many each case has. Runs on all datasets stage reference has worked on at once. It needs internet: everything a
case needs beside its question and its expectations is fetched here, only for the cases with a T0.

The documents of a case are chosen by date only, in the same way in every stage (windows.py, shared/pool/documents.py): its own and
every usable article of
  T0 - days_before .. T0 - buffer_days     the corpus of the case, which stage relevance judges
  known .. known + days_after              what stage causes reads (``known``: the day the outcome became known)
A topic filter would leave out what is not worded like the question, and the causes nobody thought of are of that kind.

Usable: English, and at least ``news.min_words`` words (external/news.py). A dataset without news (``news.use: false``:
Dr-CiK, whose world is synthetic) has its own documents only, so its corpora are much smaller: read results per dataset.

Four steps:

  1. download   the forecast-news days of these cases, once for all datasets        (external/forecast_news.py)
  2. texts      the text of the own documents a release names by URL only            (texts.py)
  3. build      the usable articles of these days, stored a day at a time in data_build/forecast_news/ (those stage reference
                stored for its judge are there already), and the manifest            (build.py)
  4. coverage   per case, how many documents it has, and the forecast-news days that are missing    (coverage.py)

Without internet, or when a service does not answer, the stage goes on with what is here and says what is missing: run it again.

It writes to data_build/2_articles/: manifest.json, excluded.jsonl, coverage.jsonl, sample.jsonl and funnel.json ({dataset: entry});
the documents step texts recovered in 2_articles/<dataset>/. It writes no cases, so the
stages after it read the cases as stage reference left them (``registry.NO_CASES``), without those of excluded.jsonl. The stage
always takes every case with a T0 (no ``--limit``).

Which articles a case has never depends on y, y_hat or causes: only on T0 and the day the outcome was known.
The manifest has a ``version`` per dataset. Run this stage again after stage reference: it names the
stages that worked on the old version and have to run again (their LLM calls on unchanged documents come from the cache).

Options: ``news`` of the config (what is usable, ``workers``; the same for all datasets, but for ``use``),
``relevance.buffer_days``, ``articles`` (step texts). The days: --days-before and --days-after; the manifest records them, and a
later stage that wants more days stops. The lines and the table the stage prints, and its part of ``--status``: report.py.

Excludes: ``outside_news``, when the forecast-news repository has no day at all of a case's corpus, or none after its outcome
(a case without documents is counted, not excluded).
Metrics: ``forecast_news`` (days needed, present, missing), ``texts``; ``pool`` (the version, the articles, the dataset's own documents);
cases with documents; ``before_t0`` and ``after_outcome``: quartiles of the own documents and the articles per case; the days missing.
"""

from dataset_creation.external import forecast_news
from dataset_creation.external.recovery import step
from dataset_creation.pipeline.samples import cut
from dataset_creation.shared.pool import store
from dataset_creation.stages.articles import build, coverage, report, texts
from dataset_creation.stages.articles.report import status  # noqa: F401  (``--status``)
from utils import console, web
from utils.io import write_jsonl

STEPS = ("download", "texts", "build", "coverage")


def run_all(run) -> None:
    steps = console.Steps("articles", STEPS)
    plan = build.plan(run.contexts)

    def shared(step: str, work) -> bool:
        """A step for all datasets at once: if it fails, no dataset can go on."""
        try:
            console.line("all datasets", work())
            return True
        except Exception as e:
            for ctx in run.active():
                run.failed[ctx.dataset] = f"{step}: {type(e).__name__}: {e}"
            console.line("all datasets", f"FAILED: {type(e).__name__}: {e}")
            return False

    online = web.online()
    metrics: dict[str, dict] = {d: {} for d in run.contexts}   # of the steps, for the funnel

    def download() -> str:
        found, text = forecast_news.fetch({d: plan.news_days(d) for d in run.contexts}, online.hub)
        for d in run.contexts:
            metrics[d]["forecast_news"] = found.get(d)
        outside = {d: n for d, n in plan.mark_outside().items() if n}
        return text + (f"; outside the news: {', '.join(f'{n:,} cases of {d}' for d, n in outside.items())}" if outside else "")
    steps.start("download", str(online))
    if not shared("download", download):
        return

    budget = step.budget(next(iter(run.contexts.values())).cfg["articles"])
    steps.start("texts", step.note(online, budget))

    def texts_one(ctx) -> str:
        metrics[ctx.dataset]["texts"], text = texts.run(ctx, plan.eligible(ctx.dataset), online, budget)
        return text
    run.each("texts", texts_one)

    steps.start("build")
    manifest: dict = {}

    def stored() -> str:
        made, filled = build.build(plan)
        manifest.update(made)
        return report.built(made, filled)
    if not shared("build", stored):
        return
    old = build.to_run_again(manifest["datasets"])
    if old:
        console.line("all datasets", f"worked on another version of the articles, run again: {old}")

    steps.start("coverage")
    rows: dict[str, list[dict]] = {}

    def coverage_one(ctx) -> str:
        rows[ctx.dataset], result, cases = coverage.run(ctx, plan.cases[ctx.dataset], manifest, metrics[ctx.dataset])
        return report.coverage(run.collect(ctx, result, cases, lambda c: cut(coverage.sample_view(c))))
    run.each("coverage", coverage_one)
    # one file each for all datasets; a dataset that failed keeps no rows, entry or sample
    write_jsonl(store.COVERAGE_FILE, (r for d in run.contexts if d in rows for r in rows[d]))
    run.write_shared(store.SAMPLE_FILE)
    console.detail(f"coverage, funnel and sample of {len(rows)} datasets -> {store.COVERAGE_FILE.parent}")

    console.say("articles: done" if not run.failed else "articles: done, with failures")
    report.table(run)
