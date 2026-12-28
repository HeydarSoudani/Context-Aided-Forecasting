"""What a dataset gives stage causes: the module ``datasets/<name>/causes.py``, every part optional
(``Hooks`` holds the defaults).

    miss(case) -> Miss     how the miss is worded for the LLM steps: the question, the answer that came
                           true and the one that was expected (default: as they are)
    passages(case, docs, max_chars) -> list[Candidate] | None   the passages to read in place of the default ones
                           (None: the case's own documents and selected articles from the day the outcome
                           was known, prepare.py). ``docs``: doc_id -> Doc, the dataset's
                           documents; ``max_chars``: the longest passage (``max_doc_chars`` of the config)

The wording of step extract can be the dataset's too: prompts/cause_extraction/<name>.txt (its rules and examples;
else default.txt).
"""

import re
from dataclasses import dataclass
from types import ModuleType

from dataset_creation import registry
from dataset_creation.corpora.merged import Candidate
from dataset_creation.schema import Case, Doc

MAX_CRITERIA = 600


@dataclass(frozen=True)
class Miss:
    question: str
    happened: str        # y
    expected: str        # y_hat


def expected(case: Case) -> str:
    """y_hat with its kind, the probability its source gave it, and its date."""
    r = case.reference
    chance = f", probability {r.probability:.2f}" if r.probability is not None else ""
    return f"{r.value} ({r.kind}{chance}, on {r.date})"


def default_miss(case: Case) -> Miss:
    criteria = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", case.resolution_criteria or "")).strip()
    question = case.question.strip() + (f"\nResolution: {criteria[:MAX_CRITERIA]}" if criteria else "")
    return Miss(question, str(case.meta["reference"]["y"]), expected(case))


class Hooks:
    def __init__(self, module: ModuleType | None):
        for name in ("miss", "passages"):
            if hasattr(module, name):
                setattr(self, name, getattr(module, name))

    @classmethod
    def of(cls, dataset: str) -> "Hooks":
        return cls(registry.module(dataset, "causes"))

    @staticmethod
    def miss(case: Case) -> Miss:
        return default_miss(case)

    @staticmethod
    def passages(case: Case, docs: dict[str, Doc], max_chars: int) -> list[Candidate] | None:
        return None
