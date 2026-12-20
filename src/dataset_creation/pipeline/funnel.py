"""The funnel: what a stage did to the cases of one dataset, in
data_build/<n>_<stage>/<dataset>/funnel.json (one file per stage and dataset).

Two counts, because a case can leave Task 2 and stay in Task 1:
  - cases:  read, written, and removed by reason (only source removes cases);
  - Task 2: eligible in, eligible out, and excluded by reason at this stage.
``metrics`` holds the stage's own numbers (its docstring lists them), ``config`` the options it ran
with, and ``input`` the file it read with its date and size: when that file has changed since, the
stage's output is stale (``build_dataset.py --status`` says so). The funnels are what the paper's
dataset-statistics table is built from.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from utils.io import file_signature, read_json, write_json
from utils.paths import DatasetPaths


@dataclass
class StageResult:
    n_in: int                                            # cases read
    n_out: int                                           # cases written
    removed: Counter = field(default_factory=Counter)    # reason -> cases not written
    task2_in: int = 0                                    # Task-2-eligible cases read
    task2_out: int = 0                                   # Task-2-eligible cases written
    excluded: Counter = field(default_factory=Counter)   # reason -> cases this stage took out of Task 2
    metrics: dict = field(default_factory=dict)
    config: dict | None = None                           # the options used; None = the stage's config section


def record(paths: DatasetPaths, stage: str, result: StageResult, cfg_used: dict, input_file: Path | None = None,
           limit: int | None = None) -> dict:
    entry = {
        "n_in": result.n_in,
        "n_out": result.n_out,
        "removed": dict(result.removed.most_common()),
        "task2_in": result.task2_in,
        "task2_out": result.task2_out,
        "excluded": dict(result.excluded.most_common()),
        "metrics": result.metrics,
        "config": cfg_used,
        "limit": limit,
        "input": {"file": str(input_file), "signature": file_signature(input_file)} if input_file else None,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(paths.funnel_file(stage), entry)
    return entry


def read(paths: DatasetPaths, stage: str) -> dict | None:
    """The stage's funnel entry for this dataset; None when the stage has not run."""
    path = paths.funnel_file(stage)
    return read_json(path) if path.is_file() else None


def stale(entry: dict) -> bool:
    """Whether the file the stage read has changed since it ran."""
    source = entry.get("input")
    return bool(source) and file_signature(Path(source["file"])) != source["signature"]
