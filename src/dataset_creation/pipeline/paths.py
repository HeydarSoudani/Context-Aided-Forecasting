"""Where the stages write: data_build/<n>_<stage>/, with one folder per dataset.

A stage's folder is "<its number>_<its name>" in the run order of ``registry.STAGES``:
data_build/0_source, 1_corpus, 2_reference, ... What a stage shares sits at the folder's root, what
it writes per dataset in ``<dataset>/``. A ``--limit`` run writes the same layout under
data_build/_limit/. The roots themselves (CAF_BUILD_ROOT, ...) are in utils/paths.py.
"""

from dataclasses import dataclass
from pathlib import Path

from dataset_creation.registry import STAGES
from utils.paths import BUILD_ROOT, DATA_ROOT

LIMIT_ROOT = BUILD_ROOT / "_limit"       # what a --limit run writes: the same layout, never the real output


def stage_folder(stage: str) -> str:
    return f"{STAGES.index(stage)}_{stage}"


def stage_root(stage: str, root: Path = BUILD_ROOT) -> Path:
    """data_build/<n>_<stage>/: what the stage shares at its root, and one folder per dataset."""
    return root / stage_folder(stage)


MERGED_CORPUS = stage_root("corpus")     # the merged corpus (corpus.jsonl) and the forecast-news selection
CORPUS_MANIFEST = MERGED_CORPUS / "manifest.json"   # its counts, inputs and version (stage corpus, build.py)


@dataclass(frozen=True)
class DatasetPaths:
    """The folders of one source dataset: data_build/<n>_<stage>/<dataset>/ for every stage."""

    name: str
    root: Path = BUILD_ROOT        # LIMIT_ROOT for what a --limit run writes

    def stage_dir(self, stage: str) -> Path:
        return stage_root(stage, self.root) / self.name

    def stage_file(self, stage: str) -> Path:
        """What a stage wrote per case: the cases themselves for source (cases.jsonl), for a later stage
        one row per case with what it decided (<stage>.jsonl: 2_reference/<dataset>/reference.jsonl)."""
        return self.stage_dir(stage) / ("cases.jsonl" if stage == "source" else f"{stage}.jsonl")

    def funnel_file(self, stage: str) -> Path:
        """The stage's counts, metrics and config for this dataset."""
        return self.stage_dir(stage) / "funnel.json"

    def docs_file(self, stage: str = "source") -> Path:
        """The documents a stage wrote (stage source: the dataset's own documents)."""
        return self.stage_dir(stage) / "documents.jsonl"

    def sample_file(self, stage: str) -> Path:
        return self.stage_dir(stage) / "sample.jsonl"

    @property
    def out(self) -> Path:
        return DATA_ROOT / self.name

    @property
    def task1(self) -> Path:
        return self.out / "task1"

    @property
    def task2(self) -> Path:
        return self.out / "task2"
