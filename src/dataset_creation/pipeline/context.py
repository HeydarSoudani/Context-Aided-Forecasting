"""What a stage gets: its dataset, config, paths, and the cases of the stage before it."""

from dataclasses import dataclass
from types import ModuleType

from dataset_creation.schema import Case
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
        return write_jsonl(self.paths.stage_file(self.stage), (c.to_dict() for c in cases))
