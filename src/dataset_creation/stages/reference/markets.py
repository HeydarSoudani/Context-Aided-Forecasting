"""Stage reference: what a market expected each day, from the daily prices of its options. For the
rules of any dataset (one expectation a day, ``daily``).

The favourite of a day is what was expected only when it is ``CLEAR``: more likely than all the other outcomes together.
Step select takes a day as T0 only when the favourite was wrong for ``wrong_days_in_a_row`` days up to it (select.py).
Forecast-Dojo and Polymarket are markets themselves (``meta.market.prices``) and share their rule, ``rules_of``; ``missed``
says, before a case exists, what step select will say of a market.
"""

from dataset_creation.external.expectations import matches
from dataset_creation.schema import Case
from dataset_creation.stages.reference import select, values
from dataset_creation.stages.reference.contract import FOUND, Expectation, Found, found, impossible, still_open
from utils.normalize import shift


MAX_SUM = 1.5   # prices of outcomes that exclude each other add up to about 1; far more: nobody trades yet and
#                 the prices are the middle of an empty order book


CLEAR = 0.5      # a favourite with a higher price is more likely than all the other outcomes together
MIN_FAVOURITE = 0.6   # the price of the wrong favourite on a day that can be T0: that one at 0.53 does not come true is no surprise
SETTLED = 0.99   # y's price once the outcome is known. Lower (0.95), a near certainty days before the event counts too


def settled(series: list, level: float) -> str | None:
    """The last day before an option's price settled: the day before the first day from which it stays
    at or above ``level`` (a winner's price settles at 1 once the outcome is known). None if it never does."""
    first = None
    for d, p in reversed([(d, float(p)) for d, p in series if p is not None]):
        if p < level:
            break
        first = d
    return shift(first, -1) if first else None


def certain(listed: dict[str, float], top: float) -> bool:
    """Is the outcome with the highest price the favourite? Not when the prices are placeholders, nor when
    the outcomes without a price yet could together hide a higher one."""
    total = sum(listed.values())
    return total <= MAX_SUM and 1 - total < top


def timeline(prices: dict[str, list], last: str) -> list[tuple[str, str | None, float, dict[str, float]]]:
    """[(day, favourite or None on a tie, its price, every option's price)] up to ``last``."""
    series = {o: dict((d, float(p)) for d, p in s) for o, s in prices.items()}
    days = sorted({d for s in series.values() for d in s if d <= last})
    now: dict[str, float] = {}
    out = []
    for d in days:
        for o, s in series.items():
            if d in s:
                now[o] = s[d]
        if not now:
            continue
        top = max(now.values())
        leaders = [o for o, p in now.items() if p == top]
        out.append((d, leaders[0] if len(leaders) == 1 else None, top, dict(now)))
    return out


def quote(source: str, day: str, prices: dict[str, float], most: int | None = 4) -> str:
    top = sorted(prices.items(), key=lambda kv: -kv[1])
    return f"{source}, {day}: " + ", ".join(f"{o} {p:.3f}" for o, p in top[:most])


def from_prices(prices: dict[str, list], y: str, last: str, *, strict: bool = False, doc_id: str, source: str, holder: str, **info) -> Found:
    """The favourite of each day up to ``last``; it is wrong when it is not ``y``. A day whose favourite is not
    ``CLEAR`` has none; ``strict``: nor has one whose favourite is not ``certain`` (events with many outcomes)."""
    view = [(d, f if p > CLEAR else None, p, listed) for d, f, p, listed in timeline(prices, last)]
    if strict:
        view = [(d, f if certain(listed, p) else None, p, listed) for d, f, p, listed in view]
    if not view:
        return impossible("market_opened_too_late", **info)
    return found([Expectation(date=d, value=favourite, source="market", doc_id=doc_id, kind="market", holder=holder,
                              quote=quote(source, d, listed), probability=round(price, 4), y_probability=listed.get(y, 0.0),
                              wrong=favourite is not None and favourite != y)
                  for d, favourite, price, listed in view], daily=True, **info)


def known_of(prices: dict[str, list], y: str, closed: str) -> str:
    """The day the outcome of a market became known: the day it closed, or before it the day y's price ``settled``."""
    return min(closed, settled(prices.get(y) or [], SETTLED) or closed)


def rules_of(case: Case, cfg: dict, known: str, strict: bool) -> Found:
    """The rules of a case that is a market itself: its clear favourite of each day, up to ``min_gap_days`` before ``known``."""
    market = case.meta["market"]
    info = {"market": market["slug"], "category": case.meta["category"]}
    if not market["prices"]:
        return impossible("no_market_prices", **info)
    out = from_prices(market["prices"], case.answer, shift(known, -int(cfg["min_gap_days"])), strict=strict,
                      doc_id=f"polymarket/{market['slug']}", source=f"Polymarket ({market['slug']})", holder="Polymarket traders", **info)
    out.min_favourite = MIN_FAVOURITE
    return out


def missed(prices: dict[str, list], y: str, closed: str, cfg: dict, strict: bool, min_favourite: float = 0.0) -> tuple["select.Day | None", list, str | None]:
    """(the day step select will take as T0 of a market, its days, or why there is none: ``select.pick``). ``cfg``: the
    options of stage reference; ``min_favourite``: as the dataset's rules give it (``Found.min_favourite``)."""
    known = known_of(prices, y, closed)
    seen = from_prices(prices, y, shift(known, -int(cfg["min_gap_days"])), strict=strict, doc_id="", source="", holder="")
    if seen.status != FOUND:
        return None, [], seen.reason
    seen.min_favourite = min_favourite
    return select.pick(seen, y, y, "mcq", list(prices), known, cfg, earliest=shift(known, -int(cfg["days_before"])))


def y_price(case: Case, t0: str, days: list, cfg: dict) -> dict:
    """``report`` of such a case: the price of y at T0."""
    return {"y_price_at_t0": round(next(d for d in days if d.date == t0).expectation.y_probability, 3)}


def matched(case: Case, cfg: dict) -> Found:
    """The case's Polymarket event of the match file; open without one, or while it is not confirmed. The outcome was known
    when the price of y settled, if that was before T1 (``Found.known``)."""
    match = matches.load(case.dataset).get(case.case_id)
    if match is None or match["confirmed"] is False:
        return still_open()
    if match["confirmed"] is None and not cfg.get("unconfirmed_matches"):
        return still_open(market_match="not confirmed yet")
    info = {"market": match["title"], "event": match["event"], "match_confirmed": bool(match["confirmed"])}
    prices = matches.option_prices(match)
    if not prices:
        return still_open(**info, market_match="prices not fetched")
    if match["options"] == "all":   # the event's outcomes are the answers: y is the one that won
        y = case.answer
        prices = {y if label == match["won"] else label: s for label, s in prices.items()}
    else:
        y = values.normalize(case.answer, case.answer_type, list(match["options"]))
    if y not in prices:
        return impossible("answer_not_in_market", **info)
    close = timeline(prices, "9999-12-31")[-1]
    if close[1] is not None and close[1] != y:
        return impossible("answer_disagrees_with_market", **info, close=close[1])
    known = known_of(prices, y, case.t1)
    out = from_prices(prices, y, shift(known, -int(cfg["min_gap_days"])), doc_id=f"polymarket/{match['event']}",
                      source=f"Polymarket ({match['title']})", holder="Polymarket traders", strict=True, **info)
    out.known, out.min_favourite = known, MIN_FAVOURITE
    return out
