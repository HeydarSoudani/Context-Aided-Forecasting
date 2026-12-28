"""Stage corpus: what the steps hand to each other, the run of one dataset."""

from dataclasses import dataclass, field

from dataset_creation.pipeline.state import StageState


@dataclass
class State(StageState):
    docs: dict[str, list[str]] = field(default_factory=dict)    # case_id -> its corpus, by date
    about: dict[str, dict] = field(default_factory=dict)        # doc_id -> its row of the pool, without the text
