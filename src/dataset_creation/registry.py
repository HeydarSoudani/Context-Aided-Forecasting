"""The source datasets, the stages, and the modules that run them.

A stage is a module of ``stages/``. Two kinds:
  - ``questions`` and ``corpus`` run once over several datasets (``run_all(run)``): questions over those of one
    source (``SOURCES``), corpus over all that have cases. Its articles and their search index are
    shared by all;
  - the others run per dataset (``run(ctx)``).

A dataset is a package of ``datasets/``: the modules of each stage it takes part in
(``questions.py``, ``reference.py``, ...), each written against that stage's contract
(``stages/<stage>/contract.py``).
"""

import importlib
from types import ModuleType

# Where the questions come from (--source of stage questions), and the datasets of each. The existing datasets are
# releases, taken whole; Polymarket is asked for N new questions at a time.
SOURCES = {
    "existing_datasets": ("openforesight", "reform", "worldreasoner", "drcik", "forecast_dojo"),
    "polymarket": ("polymarket",),
}
DATASETS = tuple(d for own in SOURCES.values() for d in own)

# The stages in run order, each with what it does: the one list of them (the command line's help and
# ``--status`` print it). The order also numbers the stage folders of data_build/ (pipeline/paths.py).
# Stage questions writes the cases (cases.jsonl); a later stage writes one row per case with what it decided
# (<stage>.jsonl, and files for those not kept) and never the case again. A stage reads the cases of questions with the rows of the stages
# between laid over them (``apply(case, row)`` of each of those stages; pipeline/context.py).
STAGE_INFO = {
    "questions": "the questions of one source (--source): retrieved with the prices and forecasts that say what was expected, labelled, in our format",
    "corpus": "stage 1: the news every later stage reads, in two steps (--step): collect downloads and stores every article of the days around the outcome of each question, by date only; index makes them searchable (takes out the cases it cannot serve)",
    "reference": "stage 2: y_hat, T0, y != y_hat, by rule, else by an LLM; only what is certain goes on",
    "causes": "stage 3: causes of the deviation, quoted, and their developments before T0",
    "relevance": "stage 4: the documents from before T0 that report a cause or a development",
    "release": "stage 5: the corpus of each case: all its documents from before T0, those stage relevance judged among them",
    "human": "stage 6: people check a sample of what the LLM decided (the page: python -m dataset_creation.stages.human), and the report",
}
STAGES = tuple(STAGE_INFO)
SHARED = ("questions", "corpus")   # run over several datasets at once
# The steps of a stage that can be run on their own (--step), in run order; without --step all of them run.
STAGE_STEPS = {"corpus": ("collect", "index")}
# Stages whose rows are no input of the next stage, which reads what the stage before them wrote. The rows of stage corpus
# (corpus.jsonl) say which days a case has and take the few cases out that the news cannot serve (pipeline/context.py
# ``_left_at_corpus``); whether a later stage is out of date, the version in its manifest says (pipeline/funnel.py).
NO_CASES = ("corpus",)


def writers_before(name: str) -> list[str]:
    """The stages before ``name`` that its cases come from, in run order: questions (the cases), then those whose
    rows are laid over them."""
    return [s for s in STAGES[:STAGES.index(name)] if s not in NO_CASES]


def cases_from(name: str) -> str | None:
    """The stage whose file is the input of stage ``name``: the last one of ``writers_before``."""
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
    """A module of the dataset's package, ``datasets/<dataset>/<name>.py`` ("questions",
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
