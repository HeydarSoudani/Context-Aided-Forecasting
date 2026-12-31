"""Stage reference for Polymarket: the clear favourite of the market (over 0.5) on every day is what was expected that day, so
the rules cover every case and no judge is asked (there is no prompts/judge/polymarket.txt).

A market can close days after the event. The outcome was known when the price of y settled (``known``): T0 is before that
day, and stage causes reads from it on.

The draw (draw.py) decides as step select does, so both take the same day as T0.
"""

from dataset_creation.schema import Case
from dataset_creation.stages.reference import markets
from dataset_creation.stages.reference.contract import Found
from dataset_creation.stages.reference.markets import y_price as report  # noqa: F401  (the contract's)


def known(case: Case) -> str:
    return markets.known_of(case.meta["market"]["prices"], case.answer, case.t1)


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    return markets.rules_of(case, cfg, known(case), strict=not case.meta["market"]["one_market"])
