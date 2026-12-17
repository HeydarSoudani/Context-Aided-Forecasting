"""The merged corpus and the external corpora that feed it.

    store.py            the merged corpus: one JSONL file, data_build/corpus/corpus.jsonl
    forecast_news.py    external corpus (HF shash42/forecast-news): download, and the CLI
    selection.py        which forecast-news articles enter it: topic, time, English
    language.py         fastText language identification

Each dataset adds its own documents as a part (its ``source/documents.jsonl``); each module of
``EXTERNAL`` adds one more. Downloads live under CAF_CORPUS_ROOT; the corpus under CAF_BUILD_ROOT.
"""

import importlib
from types import ModuleType

EXTERNAL = ("forecast_news",)


def external(name: str) -> ModuleType:
    """A module with ``INFO``, ``download(cfg)`` and ``documents(cfg) -> Iterable[Doc]``."""
    if name not in EXTERNAL:
        raise ValueError(f"unknown external corpus {name!r}; expected one of {list(EXTERNAL)}")
    return importlib.import_module(f"{__package__}.{name}")
