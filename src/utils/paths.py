"""Where data is read and written.

Four roots, each overridable by an environment variable (a value already in the
environment wins; else the project-root ``.env``; else the default):

    CAF_RAW_ROOT     downloads and fetched text; only stage source writes (default: <repo>/data_raw)
    CAF_BUILD_ROOT   the output of every stage, one folder per stage    (default: <repo>/data_build)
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
LIMIT_ROOT = BUILD_ROOT / "_limit"       # what a --limit run writes: the same layout, never the real output
CONFIG_DIR = REPO_ROOT / "experiments" / "configs"

# The stages in run order. A stage's folder is "<its number>_<its name>": data_build/0_source, 1_corpus, ...
STAGES = ("source", "corpus", "reference", "causes", "relevance", "filter", "export")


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
        """The cases a stage wrote."""
        return self.stage_dir(stage) / "cases.jsonl"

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
