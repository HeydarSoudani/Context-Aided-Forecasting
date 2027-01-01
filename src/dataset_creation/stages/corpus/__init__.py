"""Stage corpus (stage 1): the news every later stage reads, stored and indexed once for all datasets and stages, and the text of the cases'
own documents. Runs on all datasets that have cases, at once. It is the last stage that needs internet (but for a hosted LLM).

It comes before there is a T0. That is enough, because the documents of a case are chosen by date only, in the same way in every stage
(windows.py, shared/pool/documents.py), and T0 is at most ``days_before`` days before ``known``, the day the outcome became
known. So whatever T0 stage reference finds, a case reads nothing outside
  known - 2 x days_before .. known + days_after
``known`` comes from the rules of stage reference (``known`` and ``rules`` of its contract: a market whose price settled before it
closed), so the two stages have the same day; the pipeline checks it (pipeline/funnel.py ``check_known``).
A topic filter would leave out what is not worded like the question, and the causes nobody thought of are of that kind.

Two things are called a corpus: this one, of all articles, and the corpus of a case, which is its part of T0 - days_before ..
T0 - buffer_days. Nothing is stored or indexed per case: a search is limited to the days of the case. Stage release lists them.

Usable: English, and at least ``news.min_words`` words (external/news.py). A dataset without news (``news.use: false``:
Dr-CiK, whose world is synthetic) has its own documents only, so its corpora are much smaller: read results per dataset.

Two steps, which can be run on their own (--step); without --step both run, one after the other:

collect   brings the documents: needs internet, and can take hours. Its parts:

  1. days       per case ``known``, and the days it can read                         (build.py)
  2. download   the forecast-news days of the cases, once for all datasets           (external/forecast_news.py)
  3. store      the usable articles of these days, a day at a time, in data_build/1_corpus/news/    (build.py)
  4. texts      the text of the own documents a release names by URL only, of these days    (texts.py)
  5. coverage   per case, how many documents its days have, and the forecast-news days that are missing    (coverage.py); the manifest (build.py)

index     makes the articles searchable: every stored day that is not in the BM25 index yet, whichever run stored it, is added to
          data_build/1_corpus/search_index/, which the stages with an LLM search (shared/search_space/). It needs Java 21 and no internet, and reads
          neither the cases nor --days-before and --days-after. Not with --search-space-reduction no. To build the index from the
          start, delete its folder and run the step again. A check of the finished index: src/retriever/indexing/index_test.py

Without internet, or when a service does not answer, collect goes on with what is here and says what is missing: run it again. Run both
again also after new questions: they add their days. Collect alone ends with how many stored days are not indexed yet; a later stage
does not judge a case on a part of its days.

The files, in data_build/1_corpus/:
  manifest.json              the days, the options of ``news``, a version per dataset     (build.py)
  news/<YYYY-MM>/            the usable articles, two files per day: <day>.jsonl, <day>.lookup.jsonl    (shared/pool/store.py)
  search_index/              their search index: all that index writes
  <dataset>/corpus.jsonl     one row per case: its status, ``known``, its coverage        (coverage.py)
  <dataset>/documents.jsonl  the own documents whose text was fetched, if any             (texts.py)
  <dataset>/funnel.json      the counts
The stages after it read the cases as stage questions left them (``registry.NO_CASES``), without those its rows exclude. The stage
always takes every case (no ``--limit``).

The manifest has a ``version`` per dataset. When it changes, the stage names those that worked on the old version and have to run again
(their LLM calls on unchanged documents come from the cache).

Options: ``news`` of the config (what is usable, ``workers``; the same for all datasets, but for ``use``),
``relevance.buffer_days``, ``corpus`` (step texts). The days: --days-before and --days-after; the manifest records them, and a
later stage that wants more days stops. The lines and the table the stage prints, and its part of ``--status``: report.py.

Excludes: ``outside_news``, when the forecast-news repository has no day at all of those before the outcome of a case, or none after it
(a case without documents is counted, not excluded).
Metrics: ``forecast_news`` (days needed, present, missing), ``texts``; ``pool`` (the version, the articles, the dataset's own documents);
``known_before_t1``; cases with documents; ``before_outcome`` and ``after_outcome``: quartiles of the own documents and the articles per
case; the days missing.
"""

from dataset_creation.external import forecast_news
from dataset_creation.external.recovery import step
from dataset_creation.pipeline import runner
from dataset_creation.shared.pool import store
from dataset_creation.shared.search_space import news_index
from dataset_creation.stages.corpus import build, coverage, report, texts
from dataset_creation.stages.corpus.report import status  # noqa: F401  (``--status``)
from utils import console, web

COLLECT = ("days", "download", "store", "texts", "coverage")


def run_all(run) -> None:
    """``run.step``: collect, index, or None for both."""
    if run.step != "index":
        collect(run)
        if not run.active():
            return
    if run.step == "index" or (run.step is None and searched(run)):
        index(run)


def searched(run) -> bool:
    """Does an LLM judge the best articles only (--search-space-reduction yes)? Else no index is needed."""
    return bool((next(iter(run.contexts.values())).cfg.get("search") or {}).get("use"))


def collect(run) -> None:
    steps = console.Steps("corpus collect", COLLECT)
    steps.start("days")
    plan = build.plan(run.contexts)
    for d in run.contexts:
        console.line(d, report.days(plan, d))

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

    steps.start("store")
    if not shared("store", lambda: report.stored(build.fill(plan))):
        return

    budget = step.budget(next(iter(run.contexts.values())).cfg["corpus"])
    steps.start("texts", step.note(online, budget))

    def texts_one(ctx) -> str:
        metrics[ctx.dataset]["texts"], text = texts.run(ctx, plan, online, budget)
        return text
    run.each("texts", texts_one)

    steps.start("coverage")
    manifest, counts = {}, {}

    def describe() -> str:
        for target, found in zip((manifest, counts), build.describe(plan)):
            target.update(found)
        return report.described(counts)
    if not shared("coverage", describe):
        return

    def coverage_one(ctx) -> str:
        part = manifest["datasets"][ctx.dataset]["version"], counts["datasets"][ctx.dataset]
        result = coverage.run(ctx, plan, *part, metrics[ctx.dataset])
        ctx.progress = None   # it takes every case, each time
        return report.coverage(run.finish(ctx, result))
    run.each("coverage", coverage_one)
    # last, when the rows are written: with it a later stage may start
    console.line("all datasets", f"version {build.save(manifest, [ctx.dataset for ctx in run.active()])['version']} -> {store.MANIFEST_FILE.parent}")
    old = build.to_run_again(manifest["datasets"])
    if old:
        console.line("all datasets", f"worked on another version of the articles, run again: {old}")
    report.table(run)

    console.say("corpus collect: done" + (", with failures" if run.failed else ""))
    if run.step == "collect" and searched(run) and (days := news_index.to_index()):
        console.say(f"{len(days):,} stored days are not in the search index yet: run {news_index.HOW}")


def index(run) -> None:
    """Every stored day, whichever run stored it, for all datasets at once."""
    console.say("corpus index")
    try:
        if run.step == "index" and not news_index.stored_days():
            raise RuntimeError("no article is stored: run step collect first")
        m = news_index.update(say=console.detail)
    except Exception as e:
        run.failed["all datasets"] = f"index: {type(e).__name__}: {e}"
        runner.report_failure("all datasets", e)
        return
    console.line("all datasets", f"{m['documents']:,} articles of {len(m['days']):,} days in {news_index.ROOT}")
    console.say("corpus index: done")
