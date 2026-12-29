"""Where data is read and written: the roots. The folders of the dataset-creation stages inside the
build root are in dataset_creation/pipeline/paths.py.

Downloads and fetched text are always in <repo>/data_raw (external corpora, e.g. forecast-news, in its corpora/): no
variable changes that, so a run cannot download everything again into another folder. To keep them on another disk, make
data_raw a symlink.

Two roots can be set by an environment variable (a value already in the environment wins; else the
project-root ``.env``; else the default):

    CAF_BUILD_ROOT   the output of every stage, one folder per stage    (default: <repo>/data_build)
    CAF_ANNOTATION_ROOT  the answers of people in stage human, one file per person (default: <repo>/src/dataset_creation/annotations/human; tracked by git)
"""

import os
import sys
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


for _var in ("CAF_RAW_ROOT", "CAF_CORPUS_ROOT"):   # read until December 2026: an old export or .env may still have them
    if os.environ.get(_var):
        print(f"WARNING: {_var} is set but no longer used: downloads are always in {REPO_ROOT / 'data_raw'}", file=sys.stderr)

RAW_ROOT = REPO_ROOT / "data_raw"
CORPUS_ROOT = RAW_ROOT / "corpora"
BUILD_ROOT = _root("CAF_BUILD_ROOT", REPO_ROOT / "data_build")
CHECKED_ROOT = REPO_ROOT / "src" / "dataset_creation" / "annotations"   # what is checked by hand: <stage>/<what>/<dataset>.yaml, tracked by git
ANNOTATION_ROOT = _root("CAF_ANNOTATION_ROOT", CHECKED_ROOT / "human")
CONFIG_DIR = REPO_ROOT / "experiments" / "configs"
