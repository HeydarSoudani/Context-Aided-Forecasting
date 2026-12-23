"""The sample of a stage: a few cases to read by hand, in <stage>/sample.jsonl.

Drawn (fixed seed) from the cases the stage worked on: those still eligible for Task 2
when it started, so both its successes and its exclusions are in the sample. A stage
module may define ``sample_view(case) -> dict`` to show only what a reader has to
check; without one, the whole case is written with long texts cut. It may also define
``sample_pick(cfg, cases) -> list[Case]`` to choose the cases itself (stage reference: every case
with a y_hat, and a sample of the excluded ones by reason). A stage that leaves its own files to read
writes no sample (``StageResult.sample = False``: stage reference, one file per case in cases/).
"""

import random
from typing import Any, Callable

from dataset_creation.schema import Case
from utils.io import write_jsonl

MAX_CHARS = 600


def cut(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_CHARS:
        return value[:MAX_CHARS] + f" ... [{len(value)} chars]"
    if isinstance(value, dict):
        return {k: cut(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cut(v) for v in value]
    return value


def default_view(case: Case) -> dict:
    return cut(case.to_dict())


def draw(cfg: dict, cases: list[Case]) -> list[Case]:
    """``report.sample_size`` of the cases, with the config's seed."""
    report = cfg.get("report") or {}
    return random.Random(report.get("seed", 0)).sample(cases, min(report.get("sample_size", 50), len(cases)))


def write(ctx, view: Callable[[Case], dict] | None = None,
          pick: Callable[[dict, list[Case]], list[Case]] | None = None) -> int:
    prefix = f"{ctx.stage}/"
    worked_on = [c for c in ctx.written if c.task2_excluded is None or c.task2_excluded.startswith(prefix)]
    return write_jsonl(ctx.paths.sample_file(ctx.stage), ((view or default_view)(c) for c in (pick or draw)(ctx.cfg, worked_on)))
