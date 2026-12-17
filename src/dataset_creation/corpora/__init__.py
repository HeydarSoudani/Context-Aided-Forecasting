"""The merged corpus and the external corpora that feed it.

    store.py            the merged corpus: parts, dates, lookup and search
    forecast_news.py    external corpus (HF shash42/forecast-news)

Each dataset adds its own documents as a part (its ``source/documents.jsonl``); each module of
``EXTERNAL`` adds one more. Everything lives under CAF_CORPUS_ROOT.
"""

import importlib
from types import ModuleType

EXTERNAL = ("forecast_news",)


def external(name: str) -> ModuleType:
    """A module with ``INFO``, ``download(cfg)`` and ``documents(cfg) -> Iterable[Doc]``."""
    if name not in EXTERNAL:
        raise ValueError(f"unknown external corpus {name!r}; expected one of {list(EXTERNAL)}")
    return importlib.import_module(f"{__package__}.{name}")
