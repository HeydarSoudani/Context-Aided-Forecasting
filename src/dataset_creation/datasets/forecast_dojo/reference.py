"""Stage reference for Forecast-Dojo: what the market expected on the forecast dates of the release.

Every event has the price of each outcome on three or more dates, so the rules cover every case and no judge is asked
(there is no prompts/judge/forecast_dojo.txt). The favourite of a date is what was expected that day
(stages/reference/markets.py); step select takes the date on which it was most strongly against the outcome.

T0 can only be one of these dates: the market may have been wrong on other days too. The release has no prices of them, and
is used as it is, so that y_hat can be checked against a published file.
"""

from dataset_creation.schema import Case
from dataset_creation.stages.reference import markets
from dataset_creation.stages.reference.contract import Found, impossible
from utils.normalize import shift


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    market = case.meta["market"]
    slug, info = market["slug"], {"market": market["slug"], "category": case.meta["category"]}
    if not market["prices"]:
        return impossible("no_market_prices", **info)
    return markets.from_prices(market["prices"], case.answer, shift(case.t1, -int(cfg["min_gap_days"])),
                               doc_id=f"polymarket/{slug}", source=f"Polymarket ({slug})", holder="Polymarket traders", **info)


def report(case: Case, t0: str, days: list, cfg: dict) -> dict:
    return {"y_price_at_t0": round(next(d for d in days if d.date == t0).expectation.y_probability, 3)}
