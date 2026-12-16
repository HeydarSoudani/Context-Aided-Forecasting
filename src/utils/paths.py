"""Where data is read and written.

Three roots, each overridable by an environment variable (a value already in the
environment wins; else the project-root ``.env``; else the default):

    CAF_RAW_ROOT     source downloads and per-stage build files   (default: <repo>/data_raw)
    CAF_DATA_ROOT    the built datasets (task1/, task2/)          (default: <repo>/data)
    CAF_CORPUS_ROOT  large dated corpora, e.g. forecast-news      (default: <raw root>/corpora)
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
DATA_ROOT = _root("CAF_DATA_ROOT", REPO_ROOT / "data")
CORPUS_ROOT = _root("CAF_CORPUS_ROOT", RAW_ROOT / "corpora")
CONFIG_DIR = REPO_ROOT / "experiments" / "configs"


@dataclass(frozen=True)
class DatasetPaths:
    """The folders of one source dataset."""

    name: str

    @property
    def raw(self) -> Path:
        return RAW_ROOT / self.name

    @property
    def download(self) -> Path:
        """The source release as downloaded."""
        return self.raw / "download"

    @property
    def build(self) -> Path:
        """One JSONL file per pipeline stage, plus funnel.json."""
        return self.raw / "build"

    def stage_file(self, stage: str) -> Path:
        return self.build / f"{stage}.jsonl"

    @property
    def out(self) -> Path:
        return DATA_ROOT / self.name

    @property
    def task1(self) -> Path:
        return self.out / "task1"

    @property
    def task2(self) -> Path:
        return self.out / "task2"
