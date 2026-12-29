"""Stage reference for Forecast-Dojo: what the market expected on the forecast dates of the release.

Every event has the price of each outcome on three or more dates, so the rules cover every case and no judge is asked
(there is no prompts/judge/forecast_dojo.txt). The clear favourite of a date (over 0.5) is what was expected that day
(stages/reference/markets.py); step select takes the date on which it was most strongly against the outcome.

T0 can only be one of these dates: the market may have been wrong on other days too. The release has no prices of them, and
is used as it is, so that y_hat can be checked against a published file. For the same reason the outcome counts as known on T1,
the day the market closed: in a sample of 60 events that was at most 3 days after the price had settled.
"""

from dataset_creation.schema import Case
from dataset_creation.stages.reference import markets
from dataset_creation.stages.reference.contract import Found
from dataset_creation.stages.reference.markets import y_price as report  # noqa: F401  (the contract's)


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    return markets.rules_of(case, cfg, case.t1, strict=False)
