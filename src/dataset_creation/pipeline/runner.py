"""Runs stages of ``registry.STAGES`` in order, and says how far they are (``show_status``).

``questions`` and ``articles`` run once over several datasets (``run_all(run)``); the others run per
dataset (``run(ctx)``). After each stage, in data_build/<n>_<stage>/<dataset>/: what it wrote per case
(questions: the cases, cases.jsonl; a later stage: one row per case with what it decided, <stage>.jsonl),
files to read by hand (one per case, cases/; of causes, relevance and corpus), and its counts and config in
funnel.json. Stage articles writes nothing per case: its coverage, funnel and sample sit at the root of
data_build/2_articles/ (``registry.NO_CASES``). With ``--limit N`` a stage per dataset takes the next N
cases it has not done yet and adds them to these files (pipeline/context.py).

What the stages use of it: ``Run``, a stage over all datasets; ``run_steps``, the steps of a stage per dataset.
"""

import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from dataset_creation import registry, windows
from dataset_creation.pipeline import funnel, samples
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult, record
from dataset_creation.pipeline.llm_calls import LLMUnavailable
from dataset_creation.pipeline.paths import POOL_MANIFEST, DatasetPaths, stage_root, with_cases, with_reference
from dataset_creation.schema import EXCLUDED, PENDING, UNFINISHED
from utils import console
from utils.io import read_json, write_json, write_jsonl
from utils.yaml_config import deep_merge, load_config


def resolve_stages(stage: str) -> list[str]:
    """``all``, one stage, or a range ``from:to`` (inclusive, either end may be empty)."""
    order = list(registry.STAGES)
    if stage == "all":
        return order
    if ":" in stage:
        start, end = stage.split(":", 1)
        for name in (start, end):
            if name and name not in order:
                raise ValueError(f"unknown stage {name!r}; expected one of {order}")
        i = order.index(start) if start else 0
        j = order.index(end) if end else len(order) - 1
        if i > j:
            raise ValueError(f"stage range {stage!r} runs backwards")
        return order[i:j + 1]
    if stage not in order:
        raise ValueError(f"unknown stage {stage!r}; expected one of {order}, 'all' or 'from:to'")
    return [stage]


def context(dataset: str, stage: str, config: Path, limit: int | None = None,
            overrides: dict | None = None) -> StageContext:
    """``overrides``: config values from the command line (e.g. {"llm": {"model": ...}}), over the file's."""
    return StageContext(dataset=dataset, stage=stage, previous=registry.cases_from(stage),
                        cfg=deep_merge(load_config(config, dataset), overrides or {}), limit=limit,
                        paths=DatasetPaths(dataset))


def finish(ctx: StageContext, result: StageResult) -> dict:
    """Writes the stage's funnel entry; returns it."""
    used = result.config if result.config is not None else ctx.cfg.get(ctx.stage, {})
    return record(ctx.paths, ctx.stage, result, used, ctx.input_file(), ctx.progress)


@dataclass
class Run:
    """One shared stage over its datasets. A dataset that fails a step is reported and left out
    of the following steps; the others go on."""

    stage: str
    config: Path
    contexts: dict[str, StageContext]
    source: str = "existing_datasets"   # stage questions: where the questions come from (registry.SOURCES)
    limit: int | None = None            # stage questions, Polymarket: how many new questions
    failed: dict[str, str] = field(default_factory=dict)      # dataset -> "<step>: <error>"
    summaries: dict[str, dict] = field(default_factory=dict)  # dataset -> its funnel entry
    samples: dict[str, list[dict]] = field(default_factory=dict)   # dataset -> its sample rows (``collect``)

    def active(self) -> list[StageContext]:
        return [c for d, c in self.contexts.items() if d not in self.failed]

    def each(self, step: str, work) -> None:
        """``work(ctx)`` for every dataset still in the run; it returns the line to print."""
        for ctx in self.active():
            try:
                console.line(ctx.dataset, work(ctx))
            except Exception as e:
                self.failed[ctx.dataset] = f"{step}: {type(e).__name__}: {e}"
                report_failure(ctx.dataset, e)

    def finish(self, ctx: StageContext, result: StageResult) -> dict:
        self.summaries[ctx.dataset] = finish(ctx, result)
        return self.summaries[ctx.dataset]

    def collect(self, ctx: StageContext, result: StageResult, cases: list, view) -> dict:
        """``finish`` for a stage that writes no cases (``registry.NO_CASES``): the dataset's funnel
        entry and its sample of ``cases`` are kept, and ``write_shared`` writes them once for all
        datasets. Returns the entry."""
        self.summaries[ctx.dataset] = funnel.make_entry(ctx.stage, result, ctx.cfg.get(ctx.stage, {}), ctx.input_file())
        self.samples[ctx.dataset] = [view(c) for c in samples.draw(ctx.cfg, cases)]
        return self.summaries[ctx.dataset]

    def write_shared(self, sample_file: Path) -> None:
        """The stage's one funnel file ({dataset: entry}) and one sample file, at the stage's root. A
        dataset that failed keeps no entry and no sample."""
        write_json(funnel.shared_file(self.stage), {d: self.summaries[d] for d in self.contexts if d in self.summaries})
        write_jsonl(sample_file, (r for d in self.contexts if d in self.samples for r in self.samples[d]))


def run_steps(ctx: StageContext, steps: dict[str, Callable], printed_only: Callable[[Any, str], dict] | None = None) -> StageResult:
    """The steps of a stage that runs per dataset, in order, each with its counts printed after it. The first
    gets ``ctx`` and returns the stage's state; the others get the state; the last returns the stage's
    result. The state has ``steps`` (step -> its counts, also in funnel.json) and ``reasons`` (reason ->
    cases taken out so far): what a step took out is added to its counts, as ``pending`` and ``excluded``. ``printed_only(state, step)``:
    lines for the log alone."""
    log = console.Steps(ctx.stage, tuple(steps))
    state = result = None
    for name, step in steps.items():
        log.start(name, ctx.dataset)
        if state is None:
            before, state = Counter(), step(ctx)
        else:
            before = Counter(state.reasons)
            result = step(state)
        counts = state.steps[name]
        for status, out in by_status(state.reasons - before).items():
            counts[status] = out
        console.block({**counts, **(printed_only(state, name) if printed_only else {})})
    return result


def by_status(reasons: Counter) -> dict[str, dict]:
    """{"pending": {reason: cases}, "excluded": ...}, without an empty one."""
    parts = {PENDING: {r: n for r, n in reasons.most_common() if r in UNFINISHED}, EXCLUDED: {r: n for r, n in reasons.most_common() if r not in UNFINISHED}}
    return {status: found for status, found in parts.items() if found}


def describe(summary: dict) -> str:
    cases, task2, left = summary["cases"], summary["task2"], (summary["run"].get("progress") or {}).get("left")
    return (f"done: cases {cases['in']:,} -> {cases['out']:,}; task 2 {task2['in']:,} -> {task2['out']:,}" + "".join(f"; {status}: {', '.join(f'{n:,} {r}' for r, n in task2[status].items())}" for status in (PENDING, EXCLUDED) if task2[status])
            + (f"; {left:,} cases left" if left else ""))


def run(stages: list[str], datasets: tuple[str, ...] | None, config: Path, limit: int | None = None,
        overrides: dict | None = None, source: str = "existing_datasets") -> dict[str, str]:
    """Run the stages; returns the failures (dataset -> what failed), empty when all went well. After a failure in
    a shared stage the run ends; a dataset that fails a later stage is left out of the stages after it, and the
    others go on (but not without the model: ``LLMUnavailable`` ends the run).
    ``datasets`` are those of the per-dataset stages (None: all that have cases). Stage questions takes the
    datasets of ``source``, stage articles all that stage reference has worked on. ``limit`` is for the stages per
    dataset, and for stage questions the number of new questions when they are drawn (Polymarket). An LLM the stages opened (a vLLM server) is closed at the end, also on an error."""
    import generator

    try:
        return _run(stages, datasets, config, limit, overrides, source)
    finally:
        generator.close_shared()


def _run(stages: list[str], datasets: tuple[str, ...] | None, config: Path, limit: int | None,
         overrides: dict | None, source: str = "existing_datasets") -> dict[str, str]:
    failed: dict[str, str] = {}
    for name in stages:
        if name in registry.SHARED:
            own = registry.SOURCES[source] if name == "questions" else tuple(d for d in with_reference() if d not in failed)
            if name == "articles" and (left_out := [d for d in with_cases() if d not in own]):
                console.say(f"    WARNING: the articles are built without {', '.join(left_out)}: run stage reference for them, then this again")
            if not own:
                raise RuntimeError("no dataset has a reference.jsonl: run stage reference first")
            shared = Run(name, config, {d: context(d, name, config, overrides=overrides) for d in own}, source, limit)
            registry.stage(name).run_all(shared)
            if shared.failed:
                console.say(f"{name}: FAILED for {', '.join(f'{d} ({why})' for d, why in shared.failed.items())}")
                return failed | shared.failed
            continue
        console.say(f"{name}")
        module = registry.stage(name)
        for dataset in datasets or with_cases():
            if dataset in failed:
                continue
            try:
                ctx = context(dataset, name, config, limit, overrides)
                check_pool(ctx)
                console.line(dataset, describe(finish(ctx, module.run(ctx))))
            except LLMUnavailable:
                raise
            except Exception as e:
                failed[dataset] = f"{name}: {type(e).__name__}: {e}"
                report_failure(dataset, e)
    if failed:
        console.say("FAILED: " + "; ".join(f"{d} ({why})" for d, why in failed.items()))
    return failed


def report_failure(dataset: str, e: Exception) -> None:
    """To be called where ``e`` is handled."""
    console.line(dataset, f"FAILED: {type(e).__name__}: {e}")
    console.detail(traceback.format_exc().rstrip().replace("\n", "\n    "))


def check_pool(ctx: StageContext) -> None:
    """For a stage that reads the articles: did stage articles run for the dataset's present cases (else an error)? And for a dataset
    that has news: do its days reach as far as the stage reads (windows.py)?"""
    if not funnel.uses_pool(ctx.stage):
        return
    funnel.check_pool(ctx.paths)
    if ctx.cfg["news"].get("use", True):
        warning = windows.check(ctx.stage, ctx.cfg.get(ctx.stage) or {}, read_json(POOL_MANIFEST).get("days"))
        if warning:
            console.say(f"    WARNING: {ctx.dataset}: {warning}")


def show_status(stages: list[str], config: Path, overrides: dict) -> None:
    """``build_dataset.py --status``: how far every stage is, without running anything."""
    for name in stages:
        print(f"{name}   ({stage_root(name)})")
        module = registry.stage(name)
        if hasattr(module, "status"):   # the shared stages describe their own steps
            module.status(config, overrides)
        rows = []
        for dataset in with_cases():
            paths = DatasetPaths(dataset)
            entry = funnel.read(paths, name)
            if entry is None or (name not in registry.NO_CASES and not paths.stage_file(name).is_file()):
                rows.append([dataset, "not run", "", "", "", "", "", ""])
            else:
                run, cases, task2 = entry["run"], entry["cases"], entry["task2"]
                rows.append([dataset, run["finished"][:16].replace("T", " "),
                             "-" if not run.get("input") else "CHANGED: run again" if funnel.outdated(paths, name) else "current",
                             cases["out"], (run.get("progress") or {}).get("left") or "-", task2["out"],
                             *(", ".join(f"{n} {r}" for r, n in task2[status].items()) or "-" for status in (PENDING, EXCLUDED))])
        if all(r[1] == "not run" for r in rows):
            print("  not run")
        else:
            console.table(["dataset", "last run (UTC)", "input", "cases", "left", "task 2", "pending", "excluded"], rows)
        print()
