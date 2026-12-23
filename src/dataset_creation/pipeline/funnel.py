"""The funnel: what a stage did to the cases of one dataset, in
data_build/<n>_<stage>/<dataset>/funnel.json (one file per stage and dataset). Stage corpus, which
writes nothing per case, keeps one file for all datasets, data_build/1_corpus/funnel.json: {dataset: entry}.

Two counts, because a case can leave Task 2 and stay in Task 1:
  - cases:  read, kept, and removed by reason (only source removes cases);
  - Task 2: eligible in, eligible out, and excluded by reason at this stage.
``metrics`` holds the stage's own numbers (its docstring lists them), ``config`` the options it ran
with, ``progress`` how far a stage after corpus is (cases on the way to Task 2: done before the run, new
in it, left; pipeline/context.py), and ``input`` the file it read with its date and size: when that file has changed since, the
stage's output is stale (``build_dataset.py --status`` says so). A stage after ``corpus`` also
records ``corpus_version``, the version of the merged corpus it worked on: once one has, the corpus
is frozen (stage corpus rebuilds it only when told to), and a stage whose version is no longer the
corpus's is stale too. The funnels are what the paper's dataset-statistics table is built from.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import quantiles

from dataset_creation.pipeline.paths import CORPUS_MANIFEST, STAGES, DatasetPaths, stage_root
from dataset_creation.registry import NO_CASES
from utils.io import file_signature, read_json, write_json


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
           progress: dict | None = None) -> dict:
    """Writes the dataset's funnel entry of the stage; returns it."""
    entry = make_entry(stage, result, cfg_used, input_file, progress)
    write_json(paths.funnel_file(stage), entry)
    return entry


def make_entry(stage: str, result: StageResult, cfg_used: dict, input_file: Path | None = None,
               progress: dict | None = None) -> dict:
    return {
        "n_in": result.n_in,
        "n_out": result.n_out,
        "removed": dict(result.removed.most_common()),
        "task2_in": result.task2_in,
        "task2_out": result.task2_out,
        "excluded": dict(result.excluded.most_common()),
        "metrics": result.metrics,
        "config": cfg_used,
        "progress": progress,
        "input": {"file": str(input_file), "signature": file_signature(input_file)} if input_file else None,
        **({"corpus_version": corpus_version()} if uses_corpus(stage) else {}),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def corpus_version() -> str | None:
    """The version of the merged corpus as it is now (its manifest); None when it is not built."""
    return read_json(CORPUS_MANIFEST).get("version") if CORPUS_MANIFEST.is_file() else None


def uses_corpus(stage: str) -> bool:
    """The stages after corpus work on the merged corpus."""
    return STAGES.index(stage) > STAGES.index("corpus")


def shared_file(stage: str) -> Path:
    """The one funnel file of a stage that writes no cases: {dataset: entry}."""
    return stage_root(stage) / "funnel.json"


def read(paths: DatasetPaths, stage: str) -> dict | None:
    """The stage's funnel entry for this dataset; None when the stage has not run."""
    if stage in NO_CASES:
        path = shared_file(stage)
        return read_json(path).get(paths.name) if path.is_file() else None
    path = paths.funnel_file(stage)
    return read_json(path) if path.is_file() else None


def stale(entry: dict) -> bool:
    """Whether the file the stage read, or the corpus it worked on, has changed since it ran."""
    source = entry.get("input")
    if source and file_signature(Path(source["file"])) != source["signature"]:
        return True
    return "corpus_version" in entry and entry["corpus_version"] != corpus_version()


def quartiles(numbers: list[float]) -> dict | None:
    """min, the three quartiles and max of a metric; None without values."""
    if not numbers:
        return None
    q = quantiles(numbers, n=4, method="inclusive") if len(numbers) > 1 else [numbers[0]] * 3
    return {"min": min(numbers), "q1": q[0], "median": q[1], "q3": q[2], "max": max(numbers)}
