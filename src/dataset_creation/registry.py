"""The source datasets, the stages, and the modules that run them.

A stage is a module of ``stages/``. Two kinds:
  - ``source`` and ``corpus`` run once over all datasets (``run_all(run)``): the forecast-news
    download and the merged corpus are shared, so one dataset cannot be built alone;
  - the later stages run per dataset (``run(ctx)``). A dataset replaces one with a module of the
    same name in its package, which can import the shared one and extend it.

A dataset is a package of ``datasets/`` (see its docstring for the modules it has).
"""

import importlib
from types import ModuleType

DATASETS = ("openforesight", "reform", "worldreasoner", "drcik")

# Run order. Each stage reads the previous stage's build file and writes its own.
#   source            every dataset in our format, completed, invalid records removed
#   corpus            stage 1: the merged corpus + each case's coverage
#   reference         stage 2: y_hat, T0, y != y_hat
#   causes            stage 3: causes of the deviation, from post-T0 material
#   relevance         stage 4: pre-T0 documents per cause
#   filter            stage 5: difficulty rules (designed once we have data)
#   export            the Task-1 and Task-2 releases
STAGES = ("source", "corpus", "reference", "causes", "relevance", "filter", "export")
SHARED = ("source", "corpus")   # run over all datasets at once


def _check(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {list(DATASETS)}")


def _import(name: str) -> ModuleType | None:
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
    return None


def dataset(name: str) -> ModuleType:
    """The dataset's package: INFO, RAW."""
    _check(name)
    return importlib.import_module(f"{__package__}.datasets.{name}")


def step(dataset: str, name: str) -> ModuleType | None:
    """The dataset's module of a step of stage source (download, load, complete); None without one."""
    _check(dataset)
    return _import(f"{__package__}.datasets.{dataset}.{name}")


def stage(name: str, dataset: str | None = None) -> ModuleType:
    """The module that runs stage ``name``: the dataset's own if it has one, else the shared one."""
    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; expected one of {list(STAGES)}")
    if dataset is not None and name not in SHARED:
        _check(dataset)
        own = _import(f"{__package__}.datasets.{dataset}.{name}")
        if own is not None:
            return own
    return importlib.import_module(f"{__package__}.stages.{name}")
