"""What a person decides on the questions drawn from a market (stage questions, ``--source polymarket``), before they are used for Task 2:
src/dataset_creation/annotations/questions/question_checks/<dataset>.yaml, a list of

    case, question, y, y_hat, t0, closed   the question, how it ended, and what the market expected on T0
    explainable     could a specific event, decision or development explain why it became y and not y_hat? true, false,
                    or null: not looked at yet
    same_event_as   only when there are any: questions drawn before it that seem to be about the same real event (``alike``)
    same_event      only then: true: it is the same event, leave this one out; false: another event; null: not looked at yet
    why, checked_by  optional: the reason of the label, and who gave it when it was not a person (claude)
    llm, llm_why    what the LLM said to the first question, once asked (stages/questions/explainable.py): a suggestion that decides nothing

Stage questions adds the questions that are new to it (``add``) and never removes one. When y or y_hat of a question is another one
than was looked at, it is asked again. After editing the file run the stage again, also with ``--limit 0``. A question not decided yet is
out of Task 2 (``why_not``); ``questions.unchecked: true`` uses it all the same, for a trial only.
"""

from datetime import date
from functools import lru_cache

import yaml

from utils.io import file_signature, replacing
from utils.paths import CHECKED_ROOT

FOLDER = CHECKED_ROOT / "questions" / "question_checks"
SEEN = ("y", "y_hat")   # what a person looked at: another one is asked again
HEADER = """# The questions drawn from the market, to be checked by a person. See src/dataset_creation/shared/question_checks.py.
#   explainable: could a specific event, decision or development explain why it became y and not y_hat? true or false
#   same_event (only on some): is it about the same real event as the questions of same_event_as? true or false
# Then run stage questions again (--source polymarket --limit 0).
"""

SAME_DAYS = 7       # two questions on one event close at most so many days apart ...
SAME_WORDS = 0.6    # ... and share this part of the words of the shorter title
_SMALL = set("a an the will be is are was who what which when how many much of in on by at to for from before after end and or with "
             "win wins winner any his her their it its as us u s x".split())


def alike(title: str, closed: str, other: str, other_closed: str) -> bool:
    """May two questions be about the same event? ``title``, ``other``: without dates and numbers (``series_key``)."""
    if abs((date.fromisoformat(closed) - date.fromisoformat(other_closed)).days) > SAME_DAYS:
        return False
    a, b = set(title.split()) - _SMALL, set(other.split()) - _SMALL
    return min(len(a), len(b)) >= 2 and len(a & b) / min(len(a), len(b)) >= SAME_WORDS


def path(dataset: str):
    return FOLDER / f"{dataset}.yaml"


@lru_cache(maxsize=4)
def _read(file, signature) -> list[dict]:
    return yaml.safe_load(file.read_text(encoding="utf-8")) or []


def load(dataset: str) -> dict[str, dict]:
    file = path(dataset)
    return {r["case"]: dict(r) for r in _read(file, tuple(file_signature(file)))} if file.is_file() else {}


def save(dataset: str, rows: list[dict]) -> None:
    body = "\n".join(yaml.safe_dump([r], sort_keys=False, allow_unicode=True, width=1000) for r in rows)
    with replacing(path(dataset)) as tmp:
        tmp.write_text(HEADER + "\n" + body, encoding="utf-8")
    _read.cache_clear()


def add(dataset: str, questions: list[dict]) -> int:
    """Adds the questions not in the file yet: {case, question, y, y_hat, t0, closed, same_event_as}; returns how many."""
    checks, new = load(dataset), 0
    for q in questions:
        before = checks.get(q["case"])
        if before is not None and all(before.get(k) == q[k] for k in SEEN):
            continue
        row = {k: v for k, v in q.items() if k != "same_event_as"} | {"explainable": None}
        if q["same_event_as"]:
            row |= {"same_event_as": q["same_event_as"], "same_event": None}
        checks[q["case"]] = row
        new += 1
    if new:
        save(dataset, list(checks.values()))
    return new


def undecided(row: dict) -> bool:
    """Is there something left to decide? Not on a question that is out already."""
    return why_not(row) == "not_checked_yet"


def why_not(row: dict | None, unchecked: bool = False) -> str | None:
    """Why a question is not used for Task 2; None: it is. ``unchecked``: use those not decided yet."""
    row = row or {"explainable": None}
    if row["explainable"] is False:
        return "not_explainable"
    if row.get("same_event") is True:
        return "same_event_as_another"
    if not unchecked and (row["explainable"] is None or ("same_event" in row and row["same_event"] is None)):
        return "not_checked_yet"
    return None
