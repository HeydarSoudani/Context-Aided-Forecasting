"""The sample of a stage: a few cases to read by hand, in <stage>/sample.jsonl.

Drawn (fixed seed) from the cases the stage worked on: those still eligible for Task 2
when it started, so both its successes and its exclusions are in the sample. A stage
module may define ``sample_view(case) -> dict`` to show only what a reader has to
check; without one, the whole case is written with long texts cut.
"""

import random
from typing import Any, Callable

from dataset_creation.schema import Case
from utils.io import write_jsonl

MAX_CHARS = 600


def _cut(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_CHARS:
        return value[:MAX_CHARS] + f" ... [{len(value)} chars]"
    if isinstance(value, dict):
        return {k: _cut(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cut(v) for v in value]
    return value


def default_view(case: Case) -> dict:
    return _cut(case.to_dict())


def write(ctx, view: Callable[[Case], dict] | None = None) -> int:
    cfg = ctx.cfg.get("report") or {}
    prefix = f"{ctx.stage}/"
    worked_on = [c for c in ctx.written if c.task2_excluded is None or c.task2_excluded.startswith(prefix)]
    rng = random.Random(cfg.get("seed", 0))
    picked = rng.sample(worked_on, min(cfg.get("sample_size", 50), len(worked_on)))
    return write_jsonl(ctx.paths.sample_file(ctx.stage), ((view or default_view)(c) for c in picked))
