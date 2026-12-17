"""What a stage gets: its dataset, config, paths, and the cases of the stage before it.

Stage source removes the invalid cases. Every later stage writes every case it read. A case that cannot continue
to Task 2 is marked with ``exclude`` and stays in the file as a Task-1 case; the next
stage works on ``eligible`` cases only.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from dataset_creation.pipeline.funnel import StageResult
from typing import Iterable

from dataset_creation.schema import Case, Doc
from utils.io import iter_jsonl, write_jsonl
from utils.paths import DatasetPaths


@dataclass
class StageContext:
    dataset: str
    stage: str
    previous: str | None          # the stage whose build file this one reads (None for source)
    cfg: dict
    paths: DatasetPaths
    source: ModuleType            # the dataset's source module
    limit: int | None = None      # at most this many input cases
    config: Path | None = None    # the config file cfg came from (stage corpus reads every dataset's section)
    written: list[Case] = field(default_factory=list)   # what write_output wrote (for the sample)

    def read_input(self) -> list[Case]:
        if self.previous is None:
            raise RuntimeError("stage source has no input file")
        path = self.paths.stage_file(self.previous)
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
        return StageResult(n_in=len(cases_in), n_out=len(cases_out), removed=removed or Counter(),
                           task2_in=len(self.eligible(cases_in)), task2_out=len(self.eligible(cases_out)),
                           excluded=excluded, metrics=metrics or {})
