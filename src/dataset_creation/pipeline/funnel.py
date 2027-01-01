"""The funnel: what a stage did to the cases of one dataset, in
data_build/<n>_<stage>/<dataset>/funnel.json (one file per stage and dataset). Stage corpus, which
writes nothing per case, keeps one file for all datasets, data_build/1_corpus/funnel.json: {dataset: entry}.

An entry, in this order:
  run      when it finished; ``input``, the file it read (its path in data_build/) with its date and size (when that file has
           changed since, the stage's output is stale: ``build_dataset.py --status`` says so);
           ``progress``, how far a stage after corpus is (cases on the way to Task 2: done before the
           run, new in it, left; pipeline/context.py); ``pool_version``, of a stage after corpus (not human),
           the version of the pool (the code's name for what stage corpus stored) it worked on, for this dataset: a stage whose version is
           no longer the pool's is stale too
  cases    read (``in``) and written (``out``): no stage removes a case, it only leaves Task 2
  task2    eligible in, eligible out, and by reason those that are ``pending`` (not finished: they wait for an LLM or a person)
           and ``excluded`` at this stage: a second count, because a case can leave Task 2 and stay in Task 1. The reasons are
           the saved ones (schema.MERGED); the numbers of the steps have the exact ones
  the stage's own numbers (its docstring lists them): ``metrics``, or blocks with names of its own
           (``StageResult.sections``; stage reference: ``steps``, ``result``, ``llm``)
  config   the options it ran with
The funnels are what the paper's dataset-statistics table is built from.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import quantiles

from dataset_creation.pipeline.paths import POOL_COVERAGE, POOL_MANIFEST, STAGES, DatasetPaths, in_build, stage_root
from dataset_creation.registry import NO_CASES, writers_before
from utils.paths import BUILD_ROOT
from utils.io import file_signature, iter_jsonl, read_json, write_readable


@dataclass
class StageResult:
    n_in: int                                            # cases read
    n_out: int                                           # cases written
    task2_in: int = 0                                    # Task-2-eligible cases read
    task2_out: int = 0                                   # Task-2-eligible cases written
    pending: Counter = field(default_factory=Counter)    # reason -> cases this stage could not finish
    excluded: Counter = field(default_factory=Counter)   # reason -> cases this stage took out of Task 2
    metrics: dict = field(default_factory=dict)
    sections: dict = field(default_factory=dict)         # the stage's numbers as blocks of the entry with their own names
    config: dict | None = None                           # the options used; None = the stage's config section


def record(paths: DatasetPaths, stage: str, result: StageResult, cfg_used: dict, input_file: Path | None = None,
           progress: dict | None = None) -> dict:
    """Writes the dataset's funnel entry of the stage; returns it."""
    entry = make_entry(stage, result, cfg_used, input_file, progress, paths.name)
    write_readable(paths.funnel_file(stage), entry)   # counts that fit on a line stay on one
    return entry


def make_entry(stage: str, result: StageResult, cfg_used: dict, input_file: Path | None = None,
               progress: dict | None = None, dataset: str = "") -> dict:
    return {
        "run": {
            "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **({"input": {"file": in_build(input_file), "signature": file_signature(input_file)}} if input_file else {}),
            **({"pool_version": pool_version(dataset)} if uses_pool(stage) else {}),
            **({"progress": progress} if progress else {}),
        },
        "cases": {"in": result.n_in, "out": result.n_out},
        "task2": {"in": result.task2_in, "out": result.task2_out, "pending": dict(result.pending.most_common()), "excluded": dict(result.excluded.most_common())},
        **({"metrics": result.metrics} if result.metrics or not result.sections else {}),
        **result.sections,
        "config": cfg_used,
    }


def prune(value):
    """``value`` without its empty parts (None, {}, []), at any depth: a block of a funnel entry that
    holds only what was counted. A zero stays."""
    if isinstance(value, dict):
        kept = {k: prune(v) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v is not None and v != {} and v != []}
    return value


def pool_of(dataset: str) -> dict:
    """What the pool's manifest says of a dataset: the ``version`` of its part of the pool, and the ``cases`` it was built
    for (``cases_signature``). Empty when the pool is not built, or was built without the dataset."""
    return (read_json(POOL_MANIFEST).get("datasets") or {}).get(dataset) or {} if POOL_MANIFEST.is_file() else {}


def pool_version(dataset: str) -> str | None:
    """The version of the dataset's part of the pool, as it is now."""
    return pool_of(dataset).get("version")


def cases_signature(paths: DatasetPaths) -> str:
    """A hash of what the pool is built for: a dataset's cases and documents, as stage questions left them. Nothing of a later stage
    is in it: what stage reference decides does not make the pool old."""
    h = hashlib.sha1()
    for path in (paths.stage_file("questions"), paths.docs_file("questions")):
        h.update(path.read_bytes() if path.is_file() else b"-")
        h.update(b"\x1e")
    return h.hexdigest()[:12]


def check_pool(paths: DatasetPaths) -> None:
    """Raises when stage corpus did not run for the dataset's cases as they are now: a case that came after it would have no
    articles, and nothing would say so."""
    built = pool_of(paths.name).get("cases")
    if built != cases_signature(paths):
        what = "is not built" if not POOL_MANIFEST.is_file() else f"has no part of {paths.name}" if built is None else \
            f"was built for other cases of {paths.name}"
        raise RuntimeError(f"the corpus {what}: run stage corpus first")


def check_known(paths: DatasetPaths) -> None:
    """Raises when stage reference has another day for the outcome of a case than stage corpus had, which decides the days of its
    articles. Both take it from the same rules, so then something they read has changed since: a market match that was confirmed, say."""
    had = {r["case_id"]: r["known"] for r in iter_jsonl(POOL_COVERAGE) if r["dataset"] == paths.name} if POOL_COVERAGE.is_file() else {}
    rows = paths.stage_file("reference")   # the kept cases only
    other = [r["case_id"] for r in iter_jsonl(rows) if had.get(r["case_id"]) != r["outcome_known_date"]] if rows.is_file() else []
    if other:
        raise RuntimeError(f"stage corpus had another day for the outcome of {len(other)} cases of {paths.name} ({', '.join(other[:3])}): "
                           "run stage corpus again")


def uses_pool(stage: str) -> bool:
    """The stages after corpus work on the pool; human does not: it keeps a copy of every text it shows."""
    return STAGES.index(stage) > STAGES.index("corpus") and stage != "human"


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


def stale(entry: dict, dataset: str) -> bool:
    """Whether the file the stage read, or the dataset's part of the pool it worked on, has changed since it ran."""
    run = entry["run"]
    source = run.get("input")
    if source and file_signature(BUILD_ROOT / source["file"]) != source["signature"]:
        return True
    return "pool_version" in run and run["pool_version"] != pool_version(dataset)


def outdated(paths: DatasetPaths, stage: str) -> bool:
    """Whether the stage, or one before it that its cases come from, is ``stale`` for this dataset."""
    return any(entry is not None and stale(entry, paths.name) for entry in (read(paths, s) for s in (*writers_before(stage), stage)))


def quartiles(numbers: list[float]) -> dict | None:
    """min, the three quartiles and max of a metric; None without values."""
    if not numbers:
        return None
    q = quantiles(numbers, n=4, method="inclusive") if len(numbers) > 1 else [numbers[0]] * 3
    return {"min": min(numbers), "q1": q[0], "median": q[1], "q3": q[2], "max": max(numbers)}
