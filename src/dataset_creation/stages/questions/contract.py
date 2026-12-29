"""What a dataset gives stage questions: the modules ``questions.py`` and ``complete.py`` of
``datasets/<name>/``.

    questions.py     download(cfg) -> str               step 1: the release into data_raw/<name>/; returns the
                                                     line to print. A release without a download says what
                                                     to place where.
                  load(cfg) -> (cases, documents)    step 2: the release as it is, in our format
                  market_id(case) -> str | None      optional, of a dataset with questions from Polymarket: the event or
                                                     market a case is about, so that it is not drawn again
                  unusable(case, cfg) -> str | None  optional, step check: why a case clearly cannot be used for Task 2
    A dataset that is drawn, not taken whole (polymarket), has in questions.py, in the place of ``download``:
                  retrieve(cfg) -> (events, counts)              what is there, and passes the rules
                  draw(events, limit, taken, cfg) -> dict        adds ``limit`` of them to those drawn; the counts.
                                                     ``load`` gives the cases of all drawn so far
    complete.py   optional, step 3: what the release withholds of its questions (wording, prices), fetched again. Its parts:
                  external/recovery/step.py. The text of documents: texts.py, for stage articles (stages/articles/contract.py)

Helpers of these steps sit beside them (worldreasoner: polymarket.py).
``cfg`` is the dataset's resolved config. Step expectations asks the dataset's reference module what
to fetch (``expectations_needed``, stages/reference/contract.py).
"""

from types import ModuleType
from typing import Callable

from dataset_creation import registry
from dataset_creation.external.recovery import step


def _required(dataset: str, name: str) -> Callable:
    module = registry.module(dataset, "questions")
    if module is None or not hasattr(module, name):
        raise ImportError(f"datasets/{dataset}/questions.py must define {name}(cfg)")
    return getattr(module, name)


def download(dataset: str):
    return _required(dataset, "download")


def load(dataset: str):
    return _required(dataset, "load")


def retrieve(dataset: str):
    return _required(dataset, "retrieve")


def draw(dataset: str):
    return _required(dataset, "draw")


def market_id(dataset: str) -> Callable | None:
    return getattr(registry.module(dataset, "questions"), "market_id", None)


def unusable(dataset: str) -> Callable | None:
    return getattr(registry.module(dataset, "questions"), "unusable", None)


def complete(dataset: str) -> ModuleType | None:
    """The dataset's ``complete`` module; None when its release is complete."""
    return step.module_of(dataset, "complete")
