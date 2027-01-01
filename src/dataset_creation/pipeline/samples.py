"""What a stage leaves to read by hand: one file per case (cases/; causes, relevance, corpus), or a sample (stage articles).

``write_case_files``: cases/<case>.json, one per case the stage has something to say about beside its row. Which to read first:
the kept ones are those with ``status: kept`` in its rows.
``draw``: a few cases (``report.sample_size``, fixed seed), for the sample of stage articles; ``cut`` shortens their long texts.
"""

import random
from typing import Any, Callable

from dataset_creation.pipeline.paths import case_name
from dataset_creation.schema import Case
from utils.io import write_readable

MAX_CHARS = 600


def cut(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_CHARS:
        return value[:MAX_CHARS] + f" ... [{len(value)} chars]"
    if isinstance(value, dict):
        return {k: cut(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cut(v) for v in value]
    return value


def draw(cfg: dict, cases: list[Case]) -> list[Case]:
    """``report.sample_size`` of the cases, with the config's seed."""
    report = cfg.get("report") or {}
    return random.Random(report.get("seed", 0)).sample(cases, min(report.get("sample_size", 50), len(cases)))


def write_case_files(ctx, cases: list[Case], view: Callable[[Case], dict | None]) -> int:
    """cases/: ``view(case)`` for every case (None: nothing to read, no file); the files of an earlier run that no case of this one has are
    removed. Returns how many."""
    folder = ctx.paths.cases_dir(ctx.stage)
    names: dict[str, str] = {}
    for case in cases:
        shown = view(case)
        if shown is None:
            continue
        name = f"{case_name(case.case_id)}.json"
        if name in names:
            raise RuntimeError(f"{case.case_id} and {names[name]} have the same file name ({name}): paths.case_name")
        names[name] = case.case_id
        write_readable(folder / name, shown)
    for old in folder.glob("*.json"):
        if old.name not in names:
            old.unlink()
    return len(names)
