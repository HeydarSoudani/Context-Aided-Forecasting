"""Stage questions: questions, retrieved and filtered, in one format. Where they come from is ``--source``; the
datasets of each source are in ``registry.SOURCES``. Two parts, and then the files are written:

existing_datasets (every case, each step over every dataset before the next begins; each skips what is already done):

  retrieve  1. download        each release into data_raw/<dataset>/                        (load.py)
            2. load            each release as it is, in our format                         (load.py)
            3. forecast-news   the days of the external corpus the cases need, once         (external.py)
            4. complete        what a release withholds, fetched again and verified         (complete.py)
            5. expectations    what people expected, from outside records, once             (external.py)
  filter    6. check           invalid cases removed; cases without an answer leave Task 2  (check.py)
            7. write           cases, documents, removed cases, sample, funnel              (report.py)

polymarket (``--limit N``: N new questions, beside those of the runs before):

  retrieve  1. list            the closed events of the config's period                     (datasets/polymarket/events.py)
  filter    2. rules           those that cannot be a question for us, by reason            (the same)
            3. draw            N of the others on which the crowd was wrong, in turns over
                               the categories; needs their prices                           (datasets/polymarket/draw.py)
            4. check           the checks of the existing datasets                          (check.py)
            5. forecast-news   the days the cases need                                      (external.py)
            6. write           the same files                                               (report.py)

In the first, forecast-news comes before the filter, because step complete looks the datasets' documents up in it.
A run writes the files of its own source only. Run stage articles after it: the pool has the cases of both.

Every download and fetch of the pipeline is here: run this stage on a node with internet (on
Snellius the ``staging`` partition). The services are checked one by one (huggingface.co, the
Wayback Machine): a step whose service does not answer fetches nothing and says so, and the stage
still writes what it has. Step complete has one time budget for all datasets, which leaves time for
the steps after it inside a Slurm job (``complete.py``).

A dataset that fails a step is reported and left out of the following steps; the others go on,
and the run ends with an error. This is the only stage that removes cases.

Files, per dataset, in data_build/0_questions/<dataset>/ (``report.py``). What a dataset provides for the steps:
contract.py; the closing table and ``--status``: report.py.
"""

from collections import Counter
from dataclasses import dataclass, field

from dataset_creation import registry
from dataset_creation.external.expectations import matches
from dataset_creation.pipeline.paths import DatasetPaths
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.questions import check, complete, contract, external, load, report
from utils import console, web
from utils.io import iter_jsonl
from dataset_creation.stages.questions.report import status  # noqa: F401  (``--status``)

STEPS = {
    "existing_datasets": ("retrieve: download", "retrieve: load", "retrieve: forecast-news", "retrieve: complete",
                          "retrieve: expectations", "filter: check", "write"),
    "polymarket": ("retrieve: list", "filter: rules", "filter: draw", "filter: check", "forecast-news", "write"),
}


@dataclass
class Loaded:
    """One dataset between the steps."""

    cases: list[Case]
    docs: list[Doc]
    kept: list[Case] = field(default_factory=list)
    removed: list[tuple[Case, str]] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)   # of the steps, for the funnel
    config: dict = field(default_factory=dict)    # what the steps ran with, for the funnel


def run_all(run) -> None:
    steps = console.Steps("questions", STEPS[run.source])
    data: dict[str, Loaded] = {}
    (_polymarket if run.source == "polymarket" else _existing_datasets)(run, steps, data)

    steps.start("write")

    def write_one(ctx) -> str:
        d = data[ctx.dataset]
        summary = run.finish(ctx, report.write(ctx, d.cases, d.docs, d.kept, d.removed, d.metrics, d.config))
        return f"{ctx.paths.stage_dir('questions')}  (sample of {summary['sample']})"
    run.each("write", write_one)

    console.say("questions: done" if not run.failed else "questions: done, with failures")
    report.table(run)


def _load(run, data: dict[str, Loaded]) -> None:
    def load_one(ctx) -> str:
        cases, docs = load.run(ctx)
        data[ctx.dataset] = Loaded(cases, docs)
        return f"{len(cases):,} cases, {len(docs):,} documents ({sum(bool(d.text) for d in docs):,} with text)"
    run.each("load", load_one)


def _forecast_news(run, data: dict[str, Loaded], online: web.Online) -> None:
    needed = {ctx.dataset: external.days_of(data[ctx.dataset].cases, ctx.cfg) for ctx in run.active()}
    fn_metrics, text = external.run_forecast_news(needed, online.hub)
    for ctx in run.active():
        data[ctx.dataset].metrics["forecast_news"] = fn_metrics.get(ctx.dataset)
        data[ctx.dataset].config["forecast_news"] = external.window(ctx.cfg)
    console.line("all datasets", text)


def _check(run, data: dict[str, Loaded]) -> None:
    def check_one(ctx) -> str:
        d = data[ctx.dataset]
        d.kept, d.removed = check.run(ctx, d.cases)
        no_answer = sum(c.task2_excluded is not None for c in d.kept)
        reasons = ", ".join(f"{n} {r}" for r, n in Counter(r for _, r in d.removed).most_common())
        return (f"{len(d.kept):,} kept, {len(d.removed):,} removed" + (f" ({reasons})" if reasons else "")
                + (f"; {no_answer} without an answer: Task 1 only" if no_answer else ""))
    run.each("check", check_one)


def _existing_datasets(run, steps: console.Steps, data: dict[str, Loaded]) -> None:
    steps.start("retrieve: download")
    run.each("download", load.download)

    steps.start("retrieve: load")
    _load(run, data)

    online = web.online()
    steps.start("retrieve: forecast-news", str(online))
    _forecast_news(run, data, online)

    budget = complete.budget(next(iter(run.contexts.values())).cfg)
    steps.start("retrieve: complete", " ".join(filter(None, [str(online), f"time budget {budget.hours:g} h" if budget.hours is not None else ""])))

    def complete_one(ctx) -> str:
        d = data[ctx.dataset]
        d.metrics["complete"], d.config["complete"], text = complete.run(ctx, d.cases, d.docs, online, budget)
        d.config["max_hours"] = budget.hours
        return text
    run.each("complete", complete_one)

    steps.start("retrieve: expectations")
    found, text = external.run_expectations({ctx.dataset: data[ctx.dataset].cases for ctx in run.active()}, lambda t: console.line("", t))
    console.line("all datasets", text)
    for ctx in run.active():
        data[ctx.dataset].metrics["expectations"] = found

    steps.start("filter: check")
    _check(run, data)


def taken() -> tuple[set[str], list[str]]:
    """(the Polymarket ids, of events and markets, that are cases of an existing dataset or matched to one of its questions
    (external/expectations/matches.py; not a match found wrong); the datasets that take questions from Polymarket but have
    no cases here, so that theirs are not known)."""
    ids, unknown = set(), []
    for dataset in registry.SOURCES["existing_datasets"]:
        ids |= {str(m["event"]) for m in matches.load(dataset).values() if m["confirmed"] is not False}
        market_id = contract.market_id(dataset)
        if market_id is None:
            continue
        path = DatasetPaths(dataset).stage_file("questions")
        if path.is_file():
            ids |= {i for row in iter_jsonl(path) if (i := market_id(Case.from_dict(row)))}
        else:
            unknown.append(dataset)
    return ids, unknown


def _polymarket(run, steps: console.Steps, data: dict[str, Loaded]) -> None:
    listed: dict[str, tuple[list[dict], dict]] = {}
    drawn: dict[str, dict] = {}
    ids, unknown = taken()

    steps.start("retrieve: list")

    def list_one(ctx) -> str:
        if unknown:   # a question could be drawn that is also one of theirs
            raise RuntimeError(f"no cases of {', '.join(unknown)} here: run stage questions for the existing datasets first")
        events, counts = listed[ctx.dataset] = contract.retrieve(ctx.dataset)(ctx.cfg, console.detail)
        if not events:
            raise RuntimeError(f"no event listed ({counts['days_not_read']} of {counts['days']} days not read)")
        return (f"{counts['listed']:,} closed events, with a deadline on one of {counts['days']:,} days"
                + (f"; {counts['days_not_read']} days NOT read: run again" if counts["days_not_read"] else ""))
    run.each("list", list_one)

    steps.start("filter: rules")
    run.each("rules", lambda ctx: f"{listed[ctx.dataset][1]['passed']:,} can be a question; not: "
             + ", ".join(f"{n:,} {r}" for r, n in listed[ctx.dataset][1]["rejected"].items()))

    steps.start("filter: draw")

    def draw_one(ctx) -> str:
        d = drawn[ctx.dataset] = contract.draw(ctx.dataset)(listed[ctx.dataset][0], run.limit, ids, ctx.cfg, console.detail)
        return (f"{d['new']} new questions, {d['total']} in all (" + ", ".join(f"{n} {c}" for c, n in d["categories"].items()) + ")"
                + (f"; only {d['new']} of {d['asked_for']}: no other event fits" if d["new"] < d["asked_for"] else "")
                + (f"; prices of {d['prices_not_read']} events NOT read" if d["prices_not_read"] else ""))
    run.each("draw", draw_one)

    _load(run, data)
    for ctx in run.active():
        data[ctx.dataset].metrics.update(events=listed[ctx.dataset][1], draw=drawn[ctx.dataset])
        data[ctx.dataset].config["period"] = ctx.cfg["period"]

    steps.start("filter: check")
    _check(run, data)

    online = web.online()
    steps.start("forecast-news", str(online))
    _forecast_news(run, data, online)
