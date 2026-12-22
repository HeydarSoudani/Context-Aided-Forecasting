"""Stage source: every release, completed, in one format, and checked. Runs on all datasets at once.

Seven steps, each over every dataset before the next begins; each skips what is already done:

  1. download        each release into data_raw/<dataset>/                        (download.py)
  2. load            each release as it is, in our format                         (load.py)
  3. forecast-news   the days of the external corpus the cases need, once         (forecast_news.py)
  4. complete        what a release withholds, fetched again and verified         (complete.py)
  5. expectations    what people expected, from outside records, once                (expectations.py)
  6. check           invalid cases removed; cases without an answer leave Task 2  (check.py)
  7. write           cases, documents, removed cases, sample, funnel              (write.py)

Every download and fetch of the pipeline is here: run this stage on a node with internet (on
Snellius the ``staging`` partition). The services are checked one by one (huggingface.co, the
Wayback Machine): a step whose service does not answer fetches nothing and says so, and the stage
still writes what it has. Step 4 has one time budget for all datasets, which leaves time for
steps 5 to 7 inside a Slurm job (``complete.py``).

A dataset that fails a step is reported and left out of the following steps; the others go on,
and the run ends with an error. This is the only stage that removes cases.

Files, per dataset, in data_build/0_source/<dataset>/ (``write.py``); a ``--limit`` run writes
them under data_build/_limit/ and leaves the real output alone. What a dataset provides for the
steps: contract.py; the closing table and ``--status``: report.py.
"""

from collections import Counter
from dataclasses import dataclass, field

from dataset_creation.schema import Case, Doc
from dataset_creation.stages.source import check, complete, download, expectations, forecast_news, load, report, write
from utils import console
from utils import web
from dataset_creation.stages.source.report import status  # noqa: F401  (``--status``)

STEPS = ("download", "load", "forecast-news", "complete", "expectations", "check", "write")


@dataclass
class Loaded:
    """One dataset between the steps."""

    cases: list[Case]
    docs: list[Doc]
    kept: list[Case] = field(default_factory=list)
    removed: list[tuple[Case, str]] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)   # of steps 3 and 4, for the funnel
    config: dict = field(default_factory=dict)    # what steps 3 and 4 ran with, for the funnel


def run_all(run) -> None:
    steps = console.Steps("source", STEPS)
    data: dict[str, Loaded] = {}

    steps.start("download")
    run.each("download", download.run)

    steps.start("load")

    def load_one(ctx) -> str:
        cases, docs = load.run(ctx)
        data[ctx.dataset] = Loaded(cases, docs)
        return (f"{len(cases):,} cases, {len(docs):,} documents ({sum(bool(d.text) for d in docs):,} with text)"
                + (f" [--limit {ctx.limit}]" if ctx.limit is not None else ""))
    run.each("load", load_one)

    online = web.online()
    steps.start("forecast-news", str(online))
    needed = {ctx.dataset: forecast_news.days_of(data[ctx.dataset].cases, ctx.cfg) for ctx in run.active()}
    fn_metrics, text = forecast_news.run(needed, online.hub)
    for ctx in run.active():
        data[ctx.dataset].metrics["forecast_news"] = fn_metrics.get(ctx.dataset)
        data[ctx.dataset].config["forecast_news"] = forecast_news.window(ctx.cfg)
    console.line("all datasets", text)

    budget = complete.budget(next(iter(run.contexts.values())).cfg)
    steps.start("complete", " ".join(filter(None, [str(online), f"time budget {budget.hours:g} h" if budget.hours is not None else ""])))

    def complete_one(ctx) -> str:
        d = data[ctx.dataset]
        d.metrics["complete"], d.config["complete"], text = complete.run(ctx, d.cases, d.docs, online, budget)
        d.config["max_hours"] = budget.hours
        return text
    run.each("complete", complete_one)

    steps.start("expectations")
    found, text = expectations.run({ctx.dataset: data[ctx.dataset].cases for ctx in run.active()}, lambda t: console.line("", t))
    console.line("all datasets", text)
    for ctx in run.active():
        data[ctx.dataset].metrics["expectations"] = found

    steps.start("check")

    def check_one(ctx) -> str:
        d = data[ctx.dataset]
        d.kept, d.removed = check.run(ctx, d.cases)
        no_answer = sum(c.task2_excluded is not None for c in d.kept)
        reasons = ", ".join(f"{n} {r}" for r, n in Counter(r for _, r in d.removed).most_common())
        return (f"{len(d.kept):,} kept, {len(d.removed):,} removed" + (f" ({reasons})" if reasons else "")
                + (f"; {no_answer} without an answer: Task 1 only" if no_answer else ""))
    run.each("check", check_one)

    steps.start("write")

    def write_one(ctx) -> str:
        d = data[ctx.dataset]
        summary = run.finish(ctx, write.run(ctx, d.cases, d.docs, d.kept, d.removed, d.metrics, d.config))
        return f"{ctx.paths.stage_dir('source')}  (sample of {summary['sample']})"
    run.each("write", write_one)

    console.say("source: done" if not run.failed else "source: done, with failures")
    report.table(run)
