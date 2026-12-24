"""The files a reader checks a stage with: cases/<case>.json, one per case, and which to read first
(``to_read`` of funnel.json). For the stages that leave these in place of a sample."""

import random
from collections import defaultdict
from typing import Callable

from dataset_creation.pipeline.paths import case_name
from dataset_creation.schema import Case
from utils.io import write_readable


def write(ctx, cases: list[Case], view: Callable[[Case], dict]) -> int:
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
