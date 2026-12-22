"""What stage corpus leaves in data_build/1_corpus/, and how the other stages read it.

    corpus.jsonl      the merged corpus, one row per document                     (build.py)
    selected.jsonl    per case, the forecast-news documents selected for it       (build.py)
    manifest.json     counts, inputs and the corpus's ``version``                 (build.py)
    coverage.jsonl    one row per case of every dataset: {case_id, dataset, coverage}
    sample.jsonl      cases to read by hand, of every dataset

A stage after corpus reads these through this module only, never through the modules that build them.
"""

from pathlib import Path

from dataset_creation.pipeline.paths import CORPUS_MANIFEST, MERGED_CORPUS, stage_root
from utils.io import iter_jsonl, read_json

CORPUS_FILE = MERGED_CORPUS / "corpus.jsonl"
SELECTED_FILE = MERGED_CORPUS / "selected.jsonl"
MANIFEST_FILE = CORPUS_MANIFEST


def manifest() -> dict | None:
    """The corpus's manifest; None when it is not built."""
    return read_json(MANIFEST_FILE) if MANIFEST_FILE.is_file() else None


def selected_for(prefix: str = "") -> dict[str, dict]:
    """case_id -> its row of selected.jsonl ({docs, top}) for the cases whose id starts with ``prefix``."""
    if not SELECTED_FILE.is_file():
        return {}
    return {r["case_id"]: r for r in iter_jsonl(SELECTED_FILE) if r["case_id"].startswith(prefix)}


def coverage_file(root: Path) -> Path:
    """data_build/1_corpus/coverage.jsonl (``root``: the build root, or the --limit root)."""
    return stage_root("corpus", root) / "coverage.jsonl"


def sample_file(root: Path) -> Path:
    return stage_root("corpus", root) / "sample.jsonl"
