"""What a dataset gives stage causes: the module ``datasets/<name>/causes.py``, every part optional
(``Hooks`` holds the defaults).

    miss(case) -> Miss     how the miss is worded for the LLM steps: the question, the answer that came
                           true and the one that was expected (default: as they are)
    documents(case, docs) -> list[Document] | None   the documents to read in place of the default ones (None: all of the case
                           from the day the outcome was known, prepare.py). ``docs``: doc_id -> Doc, the dataset's documents
    search_query(case, miss) -> str   what the articles are searched for (BM25; default: the question and what came true)
"""

from dataclasses import dataclass, field

from dataset_creation import registry
from dataset_creation.shared.passages import Passage as BasePassage
from dataset_creation.shared.pool.documents import Document
from dataset_creation.schema import Case, Doc, Evidence

MAX_CRITERIA = 600


@dataclass(frozen=True)
class Miss:
    question: str
    happened: str        # y
    expected: str        # y_hat
    expected_from: str = ""   # its kind, the probability its source gave it, and its date


@dataclass
class Statement:
    """What one passage gives as a cause (step extract), with its quote."""

    text: str
    evidence: Evidence
    same: list["Statement"] = field(default_factory=list)   # step select, of a case with many: those found the same before the last call
    became: str = ""                     # the id of its cause (K1; step select), else over_limit (more than ``max_causes``) or quote_missing (not in the passage)


@dataclass
class Passage(BasePassage):
    """What step extract reads. ``used``: cause | hint | outcome | cause_missing | cause_quote_missing | failed | ""
    (not about the outcome)."""

    given: list[Statement] = field(default_factory=list)   # the causes it gives, also those that do not count

    def dropped(self, why: str) -> int:
        """How many of its causes step extract dropped: ``quote_missing`` or ``over_limit``."""
        return sum(s.became == why for s in self.given)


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
    def search_query(case: Case, miss: Miss) -> str:
        """Not "Yes" or "No": BM25 would look for articles with the word "yes" in them (it leaves out "no")."""
        return case.question if miss.happened.strip().lower() in ("yes", "no") else f"{case.question} {miss.happened}"

    @staticmethod
    def documents(case: Case, docs: dict[str, Doc]) -> list[Document] | None:
        return None
