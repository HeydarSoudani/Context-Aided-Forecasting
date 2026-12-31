"""Stage reference for OpenForesight: the questions a prediction market also asked.

The release has nothing on what was expected, and its answers are names. For a question matched to a
Polymarket event (src/dataset_creation/annotations/reference/market_matches/openforesight.yaml: who wins a race, an election, an
award), the event's daily favourite is what was expected. The others are open: the judge
(stages/reference/judge.py, prompts/judge/openforesight.txt) is asked the question as it is.
"""

from dataset_creation.schema import Case
from dataset_creation.stages.reference import markets
from dataset_creation.stages.reference.contract import Found

QUESTION_FILTER = True   # some questions are about events nobody saw coming


def earliest_outcome(case: Case) -> str | None:
    """The question's own start date: the release asks what is not known yet then."""
    return case.question_start


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    return markets.matched(case, cfg)
