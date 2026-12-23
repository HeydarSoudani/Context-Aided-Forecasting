"""Runs stages of ``registry.STAGES`` in order.

``source`` and ``corpus`` run once over all datasets (``run_all(run)``); the later stages run per
dataset (``run(ctx)``). After each stage, in data_build/<n>_<stage>/<dataset>/: what it wrote per case
(source: the cases, cases.jsonl; a later stage: one row per case with what it decided, <stage>.jsonl),
a sample to read by hand in sample.jsonl (not of a stage that leaves its own files to read:
``StageResult.sample``; stage reference writes one file per case), and its counts and config in
funnel.json. Stage corpus writes nothing per case: its coverage, funnel and sample sit at the root of
data_build/1_corpus/ (``registry.NO_CASES``). With ``--limit N`` a stage after corpus takes the next N
cases it has not done yet and adds them to these files (pipeline/context.py).
"""

import traceback
from dataclasses import dataclass, field
from pathlib import Path

from dataset_creation import registry
from dataset_creation.pipeline import sample
from dataset_creation.pipeline import funnel
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult, record
from dataset_creation.pipeline.paths import DatasetPaths
from utils import console
from utils.io import write_json, write_jsonl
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


def finish(ctx: StageContext, result: StageResult, view=None, pick=None) -> dict:
    """The stage's funnel entry and its sample; returns the entry."""
    used = result.config if result.config is not None else ctx.cfg.get(ctx.stage, {})
    summary = record(ctx.paths, ctx.stage, result, used, ctx.input_file(), ctx.progress)
    if result.sample:
        summary["sample"] = sample.write(ctx, view, pick)
    return summary


@dataclass
class Run:
    """One shared stage over all datasets. A dataset that fails a step is reported and left out
    of the following steps; the others go on."""

    stage: str
    config: Path
    contexts: dict[str, StageContext]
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
                console.line(ctx.dataset, f"FAILED: {type(e).__name__}: {e}")
                console.detail(traceback.format_exc().rstrip().replace("\n", "\n    "))

    def finish(self, ctx: StageContext, result: StageResult, view=None) -> dict:
        self.summaries[ctx.dataset] = finish(ctx, result, view)
        return self.summaries[ctx.dataset]

    def collect(self, ctx: StageContext, result: StageResult, cases: list, view) -> dict:
        """``finish`` for a stage that writes no cases (``registry.NO_CASES``): the dataset's funnel
        entry and its sample of ``cases`` are kept, and ``write_shared`` writes them once for all
        datasets. Returns the entry."""
        self.summaries[ctx.dataset] = funnel.make_entry(ctx.stage, result, ctx.cfg.get(ctx.stage, {}), ctx.input_file())
        self.samples[ctx.dataset] = [view(c) for c in sample.draw(ctx.cfg, cases)]
        return self.summaries[ctx.dataset]

    def write_shared(self, sample_file: Path) -> None:
        """The stage's one funnel file ({dataset: entry}) and one sample file, at the stage's root. A
        dataset that failed keeps no entry and no sample."""
        write_json(funnel.shared_file(self.stage), {d: self.summaries[d] for d in self.contexts if d in self.summaries})
        write_jsonl(sample_file, (r for d in self.contexts if d in self.samples for r in self.samples[d]))


def describe(summary: dict) -> str:
    cases, task2, left = summary["cases"], summary["task2"], (summary["run"].get("progress") or {}).get("left")
    return (f"done: cases {cases['in']:,} -> {cases['out']:,}" + (f" (removed {cases['removed']})" if cases["removed"] else "")
            + f"; task 2 {task2['in']:,} -> {task2['out']:,}" + (f" (excluded {task2['excluded']})" if task2["excluded"] else "")
            + (f"; sample of {summary['sample']}" if "sample" in summary else "")
            + (f"; {left:,} cases left" if left else ""))


def run(stages: list[str], datasets: tuple[str, ...], config: Path, limit: int | None = None,
        overrides: dict | None = None) -> dict[str, str]:
    """Run the stages; returns the failures (dataset -> what failed), empty when all went well.
    ``datasets`` are those of the per-dataset stages; the shared stages always take all, and all their
    cases (``limit`` is for the stages after them). An LLM the
    stages opened (a vLLM server) is closed at the end, also on an error."""
    import generator

    try:
        return _run(stages, datasets, config, limit, overrides)
    finally:
        generator.close_shared()


def _run(stages: list[str], datasets: tuple[str, ...], config: Path, limit: int | None,
         overrides: dict | None) -> dict[str, str]:
    for name in stages:
        if name in registry.SHARED:
            shared = Run(name, config, {d: context(d, name, config) for d in registry.DATASETS})
            registry.stage(name).run_all(shared)
            if shared.failed:
                console.say(f"{name}: FAILED for {', '.join(f'{d} ({why})' for d, why in shared.failed.items())}")
                return shared.failed
            continue
        console.say(f"{name}")
        for dataset in datasets:
            ctx = context(dataset, name, config, limit, overrides)
            module = registry.stage(name)
            console.line(dataset, describe(finish(ctx, module.run(ctx), getattr(module, "sample_view", None),
                                                  getattr(module, "sample_pick", None))))
    return {}
