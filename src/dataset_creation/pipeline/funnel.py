"""The funnel: cases in, cases out and drops by reason, per stage, in build/funnel.json.

A stage returns a ``StageResult``; the runner records it. The funnel is what the
paper's dataset-statistics table is built from.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from utils.io import read_json, write_json
from utils.paths import DatasetPaths


@dataclass
class StageResult:
    n_in: int
    n_out: int
    dropped: Counter = field(default_factory=Counter)   # reason -> cases
    extra: dict = field(default_factory=dict)            # stage-specific counts


def record(paths: DatasetPaths, stage: str, result: StageResult, cfg_used: dict) -> dict:
    path = paths.build / "funnel.json"
    funnel = read_json(path) if path.is_file() else {}
    funnel[stage] = {
        "n_in": result.n_in,
        "n_out": result.n_out,
        "dropped": dict(result.dropped.most_common()),
        **({"extra": result.extra} if result.extra else {}),
        "config": cfg_used,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(path, funnel)
    return funnel[stage]
