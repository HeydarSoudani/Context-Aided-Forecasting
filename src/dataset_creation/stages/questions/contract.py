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
                  retrieve(cfg, say) -> (events, counts)         what is there, and passes the rules
                  draw(events, limit, taken, cfg, say) -> dict   adds ``limit`` of them to those drawn; the counts.
                                                     ``load`` gives the cases of all drawn so far
    complete.py   optional, step 4: what the release withholds, fetched again and verified
        DEFAULTS                                     its options (``datasets.<name>.questions.complete`` of
                                                     the config goes over them); ``enabled`` is one
        FETCHES = False                              optional: nothing is fetched, only ``apply`` runs
        WAYBACK = False                              optional: it fetches, but not from the Wayback Machine
        fetch(cases, docs, opts, budget, online) -> dict   everything that needs our forecast-news download
                                                     or the network; resumable; its metrics, with ``finished``
        apply(cases, docs)                           what was recovered so far, into the loaded cases
        report(cases, docs, opts) -> dict            how far the recovery is
        summary(metrics) -> str                      the line to print

Helpers of these steps sit beside them (worldreasoner: polymarket.py, spans.py; reform: filings.py).
``cfg`` is the dataset's resolved config. Step expectations asks the dataset's reference module what
to fetch (``expectations_needed``, stages/reference/contract.py).
"""

from types import ModuleType
from typing import Callable

from dataset_creation import registry

COMPLETE = ("DEFAULTS", "fetch", "apply", "report", "summary")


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
    module = registry.module(dataset, "complete")
    missing = [n for n in COMPLETE if module is not None and not hasattr(module, n)]
    if missing:
        raise ImportError(f"datasets/{dataset}/complete.py lacks {', '.join(missing)}")
    return module
