"""Stage reference for Forecast-Dojo: what the market expected, every day.

The events are Polymarket's, and their daily prices are fetched there (complete.py), so the rules cover every case as those of
dataset polymarket do, and no judge is asked (there is no prompts/judge/forecast_dojo.txt): the clear favourite of a day (over
0.5) is what was expected, and the outcome was known when the price of y settled (stages/reference/markets.py).

An event whose daily prices could not be read, or do not agree with the release, has only the three or more dates of the release.
They cannot show that the market was wrong for some days in a row: ``no_daily_prices``.
"""

from dataset_creation.schema import Case
from dataset_creation.stages.reference import markets
from dataset_creation.stages.reference.contract import Found, impossible
from dataset_creation.stages.reference.markets import y_price as report  # noqa: F401  (the contract's)


def known(case: Case) -> str | None:
    market = case.meta["market"]
    return markets.known_of(market["prices"], case.answer, case.t1) if market.get("daily") and case.t1 else case.t1


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    market = case.meta["market"]
    if not market.get("daily"):
        return impossible("no_daily_prices", market=market["slug"], why=market.get("why"))
    return markets.rules_of(case, cfg, known(case), strict=not market["one_market"])
