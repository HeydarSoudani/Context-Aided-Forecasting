"""Runs stages of ``registry.STAGES`` in order on one dataset."""

import logging

from dataset_creation import registry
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
        i = order.index(start) if start else 0
        j = order.index(end) if end else len(order) - 1
        if i > j:
            raise ValueError(f"stage range {stage!r} runs backwards")
        return order[i:j + 1]
    if stage not in order:
        raise ValueError(f"unknown stage {stage!r}; expected one of {order}, 'all' or 'from:to'")
    return [stage]


def run(dataset: str, stages: list[str], cfg: dict, limit: int | None = None) -> None:
    paths = DatasetPaths(dataset)
    source = registry.source(dataset)
    order = list(registry.STAGES)
    for name in stages:
        i = order.index(name)
        ctx = StageContext(dataset=dataset, stage=name, previous=order[i - 1] if i else None,
                           cfg=cfg, paths=paths, source=source, limit=limit)
        module = registry.stage(dataset, name)
        log.info("[%s] stage %s (%s)", dataset, name, module.__name__)
        result = module.run(ctx)
        summary = record(paths, name, result, cfg.get(name, {}))
        log.info("[%s] stage %s: %d in, %d out, dropped %s", dataset, name,
                 summary["n_in"], summary["n_out"], summary["dropped"] or "none")
