"""What a stage leaves to read by hand: a sample (sample.jsonl), or one file per case (cases/).

``write_sample``: a few cases in <stage>/sample.jsonl, drawn (fixed seed) from the cases the stage worked on:
those still eligible for Task 2 when it started, so both its successes and its exclusions are in the
sample. A stage module may define ``sample_view(case) -> dict`` to show only what a reader has to check;
without one, the whole case is written with long texts cut.

``write_case_files``: cases/<case>.json, one per case, for the stages that leave these in place of a sample
(``StageResult.sample = False``: reference, causes, relevance); ``to_read`` says which to read first (funnel.json).
"""

import random
from collections import defaultdict
from typing import Any, Callable

from dataset_creation.pipeline.paths import case_name
from dataset_creation.schema import Case
from utils.io import write_jsonl, write_readable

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


def write_sample(ctx, view: Callable[[Case], dict] | None = None) -> int:
    prefix = f"{ctx.stage}/"
    worked_on = [c for c in ctx.written if c.task2_excluded is None or c.task2_excluded.startswith(prefix)]
    return write_jsonl(ctx.paths.sample_file(ctx.stage), ((view or default_view)(c) for c in draw(ctx.cfg, worked_on)))


def write_case_files(ctx, cases: list[Case], view: Callable[[Case], dict]) -> int:
    """cases/: ``view(case)`` for every case; the files of an earlier run that no case of this one has are
    removed. Returns how many."""
    folder = ctx.paths.cases_dir(ctx.stage)
    names: dict[str, str] = {}
    for case in cases:
        name = f"{case_name(case.case_id)}.json"
        if name in names:
            raise RuntimeError(f"{case.case_id} and {names[name]} have the same file name ({name}): paths.case_name")
        names[name] = case.case_id
        write_readable(folder / name, view(case))
    for old in folder.glob("*.json"):
        if old.name not in names:
            old.unlink()
    return len(names)


def to_read(cfg: dict, cases: list[Case], passed: str) -> dict:
    """The cases to read first, as their files in cases/: every case that passed the stage (under the key
    ``passed``), then ``report.sample_size`` of the excluded ones, as many of each reason as of any other
    (fixed seed)."""
    report = cfg.get("report") or {}
    rng = random.Random(report.get("seed", 0))
    by_reason: dict[str, list[Case]] = defaultdict(list)
    for c in cases:
        if c.task2_excluded:
            by_reason[c.task2_excluded.split("/", 1)[-1]].append(c)
    for group in by_reason.values():
        rng.shuffle(group)
    excluded: dict[str, list[str]] = defaultdict(list)
    size = min(report.get("sample_size", 50), sum(map(len, by_reason.values())))
    while sum(map(len, excluded.values())) < size:
        for reason, group in by_reason.items():
            if group and sum(map(len, excluded.values())) < size:
                excluded[reason].append(f"{case_name(group.pop().case_id)}.json")
    return {passed: [f"{case_name(c.case_id)}.json" for c in cases if c.task2_excluded is None], "excluded": dict(excluded)}
