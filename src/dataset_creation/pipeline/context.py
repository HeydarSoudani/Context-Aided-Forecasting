"""What a stage gets: its dataset, config, paths, and the cases of the stage before it.

Stage source removes the invalid cases. Every later stage writes every case it read. A case that
cannot continue to Task 2 is marked with ``exclude`` and stays in the file as a Task-1 case; the
next stage works on ``eligible`` cases only.

A ``--limit N`` run reads the first N cases of the real output of the stage before and writes to
data_build/_limit/ (same layout), so it never replaces a full build.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.paths import DatasetPaths
from dataset_creation.schema import Case, Doc
from utils.io import iter_jsonl, write_jsonl


@dataclass
class StageContext:
    dataset: str
    stage: str
    previous: str | None          # the stage whose cases this one reads (registry.cases_from; None for source)
    cfg: dict
    paths: DatasetPaths           # where this run writes (data_build/_limit/ for a --limit run)
    limit: int | None = None      # at most this many input cases
    written: list[Case] = field(default_factory=list)   # what write_output wrote (for the sample)

    @property
    def inputs(self) -> DatasetPaths:
        """Where the earlier stages wrote: always the real output, also for a --limit run."""
        return DatasetPaths(self.dataset)

    def input_file(self) -> Path | None:
        """The build file this stage reads (None for source)."""
        return self.inputs.stage_file(self.previous) if self.previous else None

    def read_input(self) -> list[Case]:
        path = self.input_file()
        if path is None:
            raise RuntimeError("stage source has no input file")
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run stage {self.previous!r} first")
        cases = []
        for row in iter_jsonl(path):
            cases.append(Case.from_dict(row))
            if self.limit is not None and len(cases) >= self.limit:
                break
        return cases

    def write_output(self, cases: list[Case]) -> int:
        self.written = cases
        return write_jsonl(self.paths.stage_file(self.stage), (c.to_dict() for c in cases))

    def write_removed(self, removed: list[tuple[Case, str]]) -> int:
        """The cases a stage removed, each with its reason (not read by later stages)."""
        return write_jsonl(self.paths.stage_dir(self.stage) / "removed.jsonl",
                           ({"reason": reason, "case": c.to_dict()} for c, reason in removed))

    def write_documents(self, docs: Iterable[Doc]) -> int:
        return write_jsonl(self.paths.docs_file(self.stage), (d.to_dict() for d in docs))

    @staticmethod
    def eligible(cases: list[Case]) -> list[Case]:
        """The cases still on the way to Task 2."""
        return [c for c in cases if c.task2_excluded is None]

    def exclude(self, case: Case, reason: str) -> None:
        """Take a case out of Task 2 at this stage; it stays a Task-1 case."""
        case.task2_excluded = f"{self.stage}/{reason}"

    def result(self, cases_in: list[Case], cases_out: list[Case], removed: Counter | None = None,
               metrics: dict | None = None) -> StageResult:
        """The stage's funnel entry, counted from what it read and wrote."""
        prefix = f"{self.stage}/"
        excluded = Counter(c.task2_excluded[len(prefix):] for c in cases_out
                           if c.task2_excluded and c.task2_excluded.startswith(prefix))
        # cases_in may be the very objects the stage has marked since: its own exclusions came in eligible
        task2_in = sum(c.task2_excluded is None or c.task2_excluded.startswith(prefix) for c in cases_in)
        return StageResult(n_in=len(cases_in), n_out=len(cases_out), removed=removed or Counter(),
                           task2_in=task2_in, task2_out=len(self.eligible(cases_out)),
                           excluded=excluded, metrics=metrics or {})
