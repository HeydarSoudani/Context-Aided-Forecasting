"""Runs stages of ``registry.STAGES`` in order on one dataset.

After each stage, in data_build/<dataset>/: its cases in <stage>/cases.jsonl, a sample
to read by hand in <stage>/sample.jsonl, and its counts and metrics in funnel.json.
"""

import logging

from dataset_creation import registry
from dataset_creation.pipeline import sample
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import record
from utils.paths import DatasetPaths

log = logging.getLogger(__name__)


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


def run(dataset: str, stages: list[str], cfg: dict, limit: int | None = None, config=None) -> None:
    paths = DatasetPaths(dataset)
    source = registry.source(dataset)
    order = list(registry.STAGES)
    for name in stages:
        i = order.index(name)
        ctx = StageContext(dataset=dataset, stage=name, previous=order[i - 1] if i else None,
                           cfg=cfg, paths=paths, source=source, limit=limit, config=config)
        module = registry.stage(dataset, name)
        log.info("[%s] stage %s (%s)", dataset, name, module.__name__)
        result = module.run(ctx)
        summary = record(paths, name, result, cfg.get(name, {}))
        n_sample = sample.write(ctx, getattr(module, "sample_view", None))
        log.info("[%s] stage %s: cases %d -> %d (removed %s); task 2 %d -> %d (excluded %s); sample of %d",
                 dataset, name, summary["n_in"], summary["n_out"], summary["removed"] or "none",
                 summary["task2_in"], summary["task2_out"], summary["excluded"] or "none", n_sample)
