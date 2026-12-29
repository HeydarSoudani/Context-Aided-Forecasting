"""What a dataset gives stage causes: the module ``datasets/<name>/causes.py``, every part optional
(``Hooks`` holds the defaults).

    miss(case) -> Miss     how the miss is worded for the LLM steps: the question, the answer that came
                           true and the one that was expected (default: as they are)
    passages(case, docs, max_chars) -> list[Passage] | None   the passages to read in place of the default ones
                           (None: the case's own documents and the articles on its outcome from the day the outcome
                           was known, prepare.py). ``docs``: doc_id -> Doc, the dataset's
                           documents; ``max_chars``: the longest passage (``max_doc_chars`` of the config)
"""

from dataclasses import asdict, dataclass

from dataset_creation import registry
from dataset_creation.shared.passages import Passage as BasePassage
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
        d = asdict(self)
        text = d.pop("text")
        return {**d, "answer": self.answer.model_dump() if self.answer else None, "text": text}


def expected_from(case: Case) -> str:
    """Where y_hat is from: its kind, the probability its source gave it, and its date."""
    r = case.reference
    chance = f", probability {r.probability:.2f}" if r.probability is not None else ""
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
    def passages(case: Case, docs: dict[str, Doc], max_chars: int) -> list[Passage] | None:
        return None
