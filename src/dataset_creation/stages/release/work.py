"""Stage release: what the steps hand to each other, the run of one dataset."""

from dataclasses import dataclass, field

from dataset_creation.pipeline.state import StageState
from dataset_creation.shared.pool.documents import Lookup


@dataclass
class State(StageState):
    docs: dict[str, list[str]] = field(default_factory=dict)    # case_id -> its corpus, by date
    about: dict[str, dict] = field(default_factory=dict)        # doc_id -> its row (shared/pool/store.py), without the text
    lookup: Lookup | None = None                                # the documents themselves
