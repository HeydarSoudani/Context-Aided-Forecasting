"""What a dataset gives stage causes: the module ``datasets/<name>/causes.py``, every part optional
(``Hooks`` holds the defaults).

    miss(case) -> Miss     how the miss is worded for the LLM steps: the question, the answer that came
                           true and the one that was expected (default: as they are)
    documents(case, docs) -> list[Document] | None   the documents to read in place of the default ones (None: all of the case
                           from the day the outcome was known, prepare.py). ``docs``: doc_id -> Doc, the dataset's documents
"""

from dataclasses import dataclass

from dataset_creation import registry
from dataset_creation.shared.passages import Passage as BasePassage
from dataset_creation.shared.pool.documents import Document
from dataset_creation.schema import Case, Doc

MAX_CRITERIA = 600


@dataclass(frozen=True)
class Miss:
    question: str
    happened: str        # y
    expected: str        # y_hat
    expected_from: str = ""   # its kind, the probability its source gave it, and its date


@dataclass
class Passage(BasePassage):
    """What step extract reads. ``used``: cause | hint | outcome | cause_missing | cause_quote_missing | failed | ""
    (not about the outcome)."""

    bad_quotes: int = 0            # causes dropped: their quote is not in the passage
    over_limit: int = 0            # causes dropped: more than ``max_causes``

    def shown(self) -> dict:
        return {"place": self.place, "doc_id": self.doc_id, "date": self.date, "source": self.source, "role": self.role, "title": self.title,
                "used": self.used, "bad_quotes": self.bad_quotes, "over_limit": self.over_limit,
                "answer": self.answer.model_dump() if self.answer else None, "text": self.text}


def expected_from(case: Case) -> str:
    """Where y_hat is from: its kind, the probability its source gave it, and its date."""
    r = case.reference
    chance = f", probability {r.support:.2f}" if r.kind == "market" and r.support is not None else ""
    return f"{r.kind}{chance}, on {r.date}"


def default_miss(case: Case) -> Miss:
    criteria = case.plain_criteria()
    question = case.question.strip() + (f"\nResolution: {criteria[:MAX_CRITERIA]}" if criteria else "")
    return Miss(question, str(case.meta["reference"]["y"]), str(case.reference.value), expected_from(case))


class Hooks(registry.DatasetHooks):
    MODULE = "causes"

    @staticmethod
    def miss(case: Case) -> Miss:
        return default_miss(case)

    @staticmethod
    def documents(case: Case, docs: dict[str, Doc]) -> list[Document] | None:
        return None
