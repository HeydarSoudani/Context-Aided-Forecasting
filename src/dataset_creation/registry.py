"""The source datasets, the stages, and the modules that run them.

A stage is a module of ``stages/``. Two kinds:
  - ``source`` and ``pool`` run once over all datasets (``run_all(run)``): the forecast-news
    download and the merged pool are shared, so one dataset cannot be built alone;
  - the later stages run per dataset (``run(ctx)``).

A dataset is a package of ``datasets/``: the modules of each stage it takes part in
(``source.py``, ``reference.py``, ...), each written against that stage's contract
(``stages/<stage>/contract.py``).
"""

import importlib
from types import ModuleType

DATASETS = ("openforesight", "reform", "worldreasoner", "drcik", "forecast_dojo")

# The stages in run order, each with what it does: the one list of them (the command line's help and
# ``--status`` print it). The order also numbers the stage folders of data_build/ (pipeline/paths.py).
# Stage source writes the cases (cases.jsonl); a later stage writes one row per case with what it decided
# (<stage>.jsonl) and never the case again. A stage reads the cases of source with the rows of the stages
# between laid over them (``apply(case, row)`` of each of those stages; pipeline/context.py).
STAGE_INFO = {
    "source": "every dataset in our format, completed, invalid records removed",
    "pool": "stage 1: the articles the later stages read, selected with the question only (writes no cases)",
    "reference": "stage 2: y_hat, T0, y != y_hat",
    "causes": "stage 3: causes of the deviation, quoted, and their developments before T0",
    "relevance": "stage 4: the documents from before T0 that report a cause or a development",
    "corpus": "stage 5: the corpus of each case: the documents stage relevance judged",
    "human": "stage 6: people check a sample of what the LLM decided (the page: python -m dataset_creation.stages.human), and the report",
}
STAGES = tuple(STAGE_INFO)
SHARED = ("source", "pool")   # run over all datasets at once
# Stages that write nothing per case: their output is shared and sits at their folder's root only, and
# the next stage reads what the stage before them wrote. Stage pool changes no case: it builds the
# merged pool and records each case's coverage in 1_pool/coverage.jsonl.
NO_CASES = ("pool",)


def writers_before(name: str) -> list[str]:
    """The stages before ``name`` that write per case, in run order: source (the cases), then those that
    write rows."""
    return [s for s in STAGES[:STAGES.index(name)] if s not in NO_CASES]


def cases_from(name: str) -> str | None:
    """The stage whose file is the input of stage ``name``: the last one before it that writes per case."""
    before = writers_before(name)
    return before[-1] if before else None


def _check(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {list(DATASETS)}")


def dataset(name: str) -> ModuleType:
    """The dataset's package: INFO, RAW."""
    _check(name)
    return importlib.import_module(f"{__package__}.datasets.{name}")


def module(dataset: str, name: str) -> ModuleType | None:
    """A module of the dataset's package, ``datasets/<dataset>/<name>.py`` ("source",
    "reference", ...); None without one. What each must hold is the contract of the stage
    that asks for it (``stages/<stage>/contract.py``)."""
    _check(dataset)
    full = f"{__package__}.datasets.{dataset}.{name}"
    try:
        return importlib.import_module(full)
    except ModuleNotFoundError as e:
        if e.name != full:
            raise
    return None


class DatasetHooks:
    """What a dataset gives a stage. A subclass (``stages/<stage>/contract.py``) names the dataset's module and
    holds the default of every part; what the module defines under the same name takes its place."""

    MODULE = ""   # "reference": datasets/<name>/reference.py

    def __init__(self, module: ModuleType | None):
        for name in vars(type(self)):
            if not name.startswith("_") and name != "MODULE" and hasattr(module, name):
                setattr(self, name, getattr(module, name))

    @classmethod
    def of(cls, dataset: str):
        return cls(module(dataset, cls.MODULE))


def stage(name: str) -> ModuleType:
    """The module that runs stage ``name``."""
    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; expected one of {list(STAGES)}")
    return importlib.import_module(f"{__package__}.stages.{name}")
