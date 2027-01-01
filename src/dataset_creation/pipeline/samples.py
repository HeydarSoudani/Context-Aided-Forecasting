"""What a stage leaves to read by hand: one file per case (cases/; causes, relevance, release).

``write_case_files``: cases/<case>.json, one per case the stage has something to say about beside its row. Which to read first:
the kept ones are those with ``status: kept`` in its rows.
"""

from typing import Callable

from dataset_creation.pipeline.paths import case_name
from dataset_creation.schema import Case
from utils.io import write_readable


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
