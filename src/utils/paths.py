"""Where data is read and written: the roots. The folders of the dataset-creation stages inside the
build root are in dataset_creation/pipeline/paths.py.

Four roots, each overridable by an environment variable (a value already in the
environment wins; else the project-root ``.env``; else the default):

    CAF_RAW_ROOT     downloads and fetched text; only stage questions writes (default: <repo>/data_raw)
    CAF_BUILD_ROOT   the output of every stage, one folder per stage    (default: <repo>/data_build)
    CAF_ANNOTATION_ROOT  the answers of people, one file per person (default: <repo>/annotations; tracked by git)
    CAF_CORPUS_ROOT  external corpora, e.g. forecast-news               (default: <raw root>/corpora)
"""

import os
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
ANNOTATION_ROOT = _root("CAF_ANNOTATION_ROOT", REPO_ROOT / "annotations")
CORPUS_ROOT = _root("CAF_CORPUS_ROOT", RAW_ROOT / "corpora")
CONFIG_DIR = REPO_ROOT / "experiments" / "configs"
