"""What a dataset gives stage corpus: the module ``datasets/<name>/texts.py``, for a release that names documents by URL only
(worldreasoner, reform): their text, fetched again and verified. Its parts: external/recovery/step.py. Its options:
``datasets.<name>.corpus.texts`` of the config, over its ``DEFAULTS``. It is given the cases on the way to Task 2 and all documents of the
dataset, and looks only for the documents of these cases.
"""

from types import ModuleType

from dataset_creation.external.recovery import step


def texts(dataset: str) -> ModuleType | None:
    """The dataset's ``texts`` module; None when its documents have their text."""
    return step.module_of(dataset, "texts")
