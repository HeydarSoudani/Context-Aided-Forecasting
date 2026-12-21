"""The source datasets, the stages, and the modules that run them.

A stage is a module of ``stages/``. Two kinds:
  - ``source`` and ``corpus`` run once over all datasets (``run_all(run)``): the forecast-news
    download and the merged corpus are shared, so one dataset cannot be built alone;
  - the later stages run per dataset (``run(ctx)``).

A dataset is a package of ``datasets/`` (see its docstring for the modules it has).
"""

import importlib
from types import ModuleType

from utils.paths import STAGES   # the run order; also numbers the stage folders of data_build/

DATASETS = ("openforesight", "reform", "worldreasoner", "drcik")

# Each stage reads the cases of the last stage before it that writes cases, and writes its own.
#   source            every dataset in our format, completed, invalid records removed
#   corpus            stage 1: the merged corpus + each case's coverage (writes no cases)
#   reference         stage 2: y_hat, T0, y != y_hat
#   causes            stage 3: causes of the deviation, from post-T0 material
#   relevance         stage 4: pre-T0 documents per cause
#   filter            stage 5: difficulty rules (designed once we have data)
#   export            the Task-1 and Task-2 releases
SHARED = ("source", "corpus")   # run over all datasets at once
# Stages that write no cases: their output is shared and sits at their folder's root only, and the
# next stage reads the cases of the stage before them. Stage corpus changes no case: it builds the
# merged corpus and records each case's coverage in 1_corpus/coverage.jsonl.
NO_CASES = ("corpus",)


def cases_from(name: str) -> str | None:
    """The stage whose cases stage ``name`` reads: the last one before it that writes cases."""
    before = [s for s in STAGES[:STAGES.index(name)] if s not in NO_CASES]
    return before[-1] if before else None


def _check(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {list(DATASETS)}")


def dataset(name: str) -> ModuleType:
    """The dataset's package: INFO, RAW."""
    _check(name)
    return importlib.import_module(f"{__package__}.datasets.{name}")


def step(dataset: str, name: str) -> ModuleType | None:
    """The dataset's module for a step (stage source: download, load, complete) or a stage's hooks
    (reference); None without one."""
    _check(dataset)
    module = f"{__package__}.datasets.{dataset}.{name}"
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name != module:
            raise
    return None


def stage(name: str) -> ModuleType:
    """The module that runs stage ``name``."""
    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; expected one of {list(STAGES)}")
    return importlib.import_module(f"{__package__}.stages.{name}")
