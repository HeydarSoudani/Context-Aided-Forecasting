"""The funnel: what each stage did to the cases, in data_build/<dataset>/funnel.json.

Two counts per stage, because a case can leave Task 2 and stay in Task 1:
  - cases:  read, written, and removed by reason (only source removes cases);
  - Task 2: eligible in, eligible out, and excluded by reason at this stage.
``metrics`` holds the stage's own numbers (its docstring lists them). The funnel is
what the paper's dataset-statistics table is built from.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from utils.io import read_json, write_json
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


def record(paths: DatasetPaths, stage: str, result: StageResult, cfg_used: dict) -> dict:
    path = paths.build / "funnel.json"
    funnel = read_json(path) if path.is_file() else {}
    funnel[stage] = {
        "n_in": result.n_in,
        "n_out": result.n_out,
        "removed": dict(result.removed.most_common()),
        "task2_in": result.task2_in,
        "task2_out": result.task2_out,
        "excluded": dict(result.excluded.most_common()),
        "metrics": result.metrics,
        "config": cfg_used,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(path, funnel)
    return funnel[stage]
