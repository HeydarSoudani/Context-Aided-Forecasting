"""Where data is read and written.

Four roots, each overridable by an environment variable (a value already in the
environment wins; else the project-root ``.env``; else the default):

    CAF_RAW_ROOT     downloads and fetched text; only stage source writes (default: <repo>/data_raw)
    CAF_BUILD_ROOT   the output of every stage, and the merged corpus   (default: <repo>/data_build)
    CAF_DATA_ROOT    the released datasets (task1/, task2/)             (default: <repo>/data)
    CAF_CORPUS_ROOT  external corpora, e.g. forecast-news               (default: <raw root>/corpora)
"""

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()


def _root(var: str, default: Path) -> Path:
    return Path(os.environ.get(var) or default).expanduser()


RAW_ROOT = _root("CAF_RAW_ROOT", REPO_ROOT / "data_raw")
BUILD_ROOT = _root("CAF_BUILD_ROOT", REPO_ROOT / "data_build")
DATA_ROOT = _root("CAF_DATA_ROOT", REPO_ROOT / "data")
CORPUS_ROOT = _root("CAF_CORPUS_ROOT", RAW_ROOT / "corpora")
MERGED_CORPUS = BUILD_ROOT / "corpus"    # the merged corpus (corpus.jsonl) and the forecast-news selection
CONFIG_DIR = REPO_ROOT / "experiments" / "configs"


@dataclass(frozen=True)
class DatasetPaths:
    """The folders of one source dataset."""

    name: str

    @property
    def build(self) -> Path:
        """data_build/<dataset>/: one folder per stage, plus funnel.json."""
        return BUILD_ROOT / self.name

    def stage_dir(self, stage: str) -> Path:
        return self.build / stage

    def stage_file(self, stage: str) -> Path:
        """The cases a stage wrote."""
        return self.stage_dir(stage) / "cases.jsonl"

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
