"""Stage release: what the steps hand to each other, the run of one dataset."""

from dataclasses import dataclass, field

from dataset_creation.pipeline.state import StageState
from dataset_creation.schema import Doc


@dataclass
class Corpus:
    """The corpus of one case, by reference: the articles of ``days`` without ``left_out``, and ``own``."""

    days: tuple[str, str] | None       # the first and the last; None: the dataset has no news
    own: list[str]                     # the dataset's own documents, by date
    left_out: list[str]                # articles of these days that are not in it: copies of one that is, or of a document that reports the outcome
    articles: int                      # how many are
    first: str | None                  # the dates of its documents
    last: str | None


@dataclass
class State(StageState):
    docs: dict[str, Doc]                                         # the dataset's documents
    corpora: dict[str, Corpus] = field(default_factory=dict)     # case_id -> its corpus; none of a case that waits
    shown: dict[str, tuple[str, str]] = field(default_factory=dict)   # doc_id -> (date, title), of the own and the gold documents
    documents: int = 0                                           # of all corpora, each once
    of_several: int = 0                                          # ... those in the corpus of several cases
