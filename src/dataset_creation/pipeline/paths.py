"""Where the stages write: data_build/<n>_<stage>/, with one folder per dataset.

A stage's folder is "<its number>_<its name>" in the run order of ``registry.STAGES``:
data_build/0_questions, 1_reference, 2_articles, ... What a stage shares sits at the folder's root, what
it writes per dataset in ``<dataset>/``. A ``--limit`` run writes there too: the next N cases, added
to what is done (pipeline/context.py). The roots themselves (CAF_BUILD_ROOT, ...) are in utils/paths.py.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from dataset_creation.registry import DATASETS, SOURCES, STAGES
from utils.paths import BUILD_ROOT


def stage_folder(stage: str) -> str:
    return f"{STAGES.index(stage)}_{stage}"


def stage_root(stage: str) -> Path:
    """data_build/<n>_<stage>/: what the stage shares at its root, and one folder per dataset."""
    return BUILD_ROOT / stage_folder(stage)


def in_build(path: Path) -> str:
    """A path as a file of data_build/ records it: from the build root, so that the folder can be moved
    (``BUILD_ROOT / it`` is the file again; one outside the root stays whole)."""
    return str(path.relative_to(BUILD_ROOT)) if path.is_relative_to(BUILD_ROOT) else str(path)


def case_name(case_id: str) -> str:
    """A short name of a case for a file and a line of the log: its id without the dataset, "/" as
    "_", a long run of hex digits cut to 12 ("worldreasoner/benchmark/polymarket_0x03f39d85204b24..."
    -> "benchmark_polymarket_0x03f39d85204b")."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", case_id.split("/", 1)[-1])
    return re.sub(r"[0-9a-f]{13,}", lambda m: m.group()[:12], name)


POOL_ROOT = stage_root("articles")     # the pool of articles (pool.jsonl) and what was selected after the outcome
POOL_MANIFEST = POOL_ROOT / "manifest.json"   # its counts, inputs and version (stage articles, build.py)


def outside_news_file() -> Path:
    """The cases stage articles took out of Task 2, {case_id, reason}: it writes no row per case."""
    return stage_root("articles") / "excluded.jsonl"


@dataclass(frozen=True)
class DatasetPaths:
    """The folders of one source dataset: data_build/<n>_<stage>/<dataset>/ for every stage."""

    name: str

    def stage_dir(self, stage: str) -> Path:
        return stage_root(stage) / self.name

    def stage_file(self, stage: str) -> Path:
        """What a stage wrote per case: the cases themselves for questions (cases.jsonl), for a later stage
        one row per case with what it decided (<stage>.jsonl: 1_reference/<dataset>/reference.jsonl)."""
        return self.stage_dir(stage) / ("cases.jsonl" if stage == "questions" else f"{stage}.jsonl")

    def funnel_file(self, stage: str) -> Path:
        """The stage's counts, metrics and config for this dataset."""
        return self.stage_dir(stage) / "funnel.json"

    def docs_file(self, stage: str = "questions") -> Path:
        """The documents a stage wrote (stage questions: the dataset's own; stage articles: those of them whose text it
        recovered)."""
        return self.stage_dir(stage) / "documents.jsonl"

    def sample_file(self, stage: str) -> Path:
        return self.stage_dir(stage) / "sample.jsonl"

    def cases_dir(self, stage: str) -> Path:
        """One file per case, to read by hand (``<case_name>.json``), of a stage that writes them."""
        return self.stage_dir(stage) / "cases"

    def llm_cache(self, stage: str) -> Path:
        """The cache of the stage's LLM calls (pipeline/llm_calls.py): not a result."""
        return self.stage_dir(stage) / "llm_cache.jsonl"


def with_cases() -> tuple[str, ...]:
    """The datasets the stages after questions work on: those stage questions has written cases of. Before any run: the
    existing datasets (a stage then says that their cases are missing)."""
    return tuple(d for d in DATASETS if DatasetPaths(d).stage_file("questions").is_file()) or SOURCES["existing_datasets"]


def with_reference() -> tuple[str, ...]:
    """The datasets stage articles works on: those stage reference has written rows of."""
    return tuple(d for d in with_cases() if DatasetPaths(d).stage_file("reference").is_file())
