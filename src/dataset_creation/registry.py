"""The source datasets and the stage modules that run on them.

A source dataset is a package under ``datasets/`` listed in ``DATASETS``. It must have
``source.py`` with ``INFO``, ``download(paths, cfg)`` and
``load(paths, cfg) -> (list[Case], list[Doc])``: the cases and the documents they refer to;
and may have ``complete(paths, cfg, limit) -> dict``, run between them, to fill in what the
release withholds (resumable; its metrics go to the funnel).
Stage source always runs ``pipeline/source.py``, which calls that loader.
For any other stage it may have a module of the same name with ``run(ctx)``; without
one, the shared module of ``pipeline/`` runs. A dataset module can import the shared
one and extend it.
"""

import importlib
from types import ModuleType

DATASETS = ("openforesight", "reform", "worldreasoner", "drcik")

# Run order. Each stage reads the previous stage's build file and writes its own.
#   source            the dataset in our format, invalid records removed
#   corpus            stage 1: this dataset's part of the merged corpus + coverage
#   reference         stage 2: y_hat, T0, y != y_hat
#   causes            stage 3: causes of the deviation, from post-T0 material
#   relevance         stage 4: pre-T0 documents per cause
#   filter            stage 5: difficulty rules (designed once we have data)
#   export            the Task-1 and Task-2 releases
STAGES = ("source", "corpus", "reference", "causes", "relevance", "filter", "export")


def _check(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {list(DATASETS)}")


def source(dataset: str) -> ModuleType:
    _check(dataset)
    return importlib.import_module(f"{__package__}.datasets.{dataset}.source")


def stage(dataset: str, name: str) -> ModuleType:
    """The module whose ``run(ctx)`` executes stage ``name`` on ``dataset``."""
    _check(dataset)
    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; expected one of {list(STAGES)}")
    if name == "source":  # the dataset's source.py is its loader, run by the shared stage
        return importlib.import_module(f"{__package__}.pipeline.source")
    try:
        return importlib.import_module(f"{__package__}.datasets.{dataset}.{name}")
    except ModuleNotFoundError as e:
        if e.name != f"{__package__}.datasets.{dataset}.{name}":
            raise
    return importlib.import_module(f"{__package__}.pipeline.{name}")
