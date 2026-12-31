"""Stage reference for WorldReasoner.

``rules`` covers the 88 Polymarket questions, and of the 186 news questions those that a Polymarket event
also asked: src/dataset_creation/annotations/reference/market_matches/worldreasoner.yaml says which and how its outcomes give the
question's options; the favourite of each day is what was expected (stages/reference/markets.py). The
other news questions stay open: the judge (stages/reference/judge.py, prompts/judge/worldreasoner.txt) is
asked the question as it is. The gold key events are not given to it: they often state the outcome.

The 88 Polymarket questions:

A market says what traders expected each day, so its prices are the expectations (one a day, daily):

  1. timeline   each day of the market, up to min_gap_days before the outcome was known (``known``: the day the
                price of y settled, or T1): the favourite outcome (the highest
                price; prices carried forward on days an outcome has none) and its price. A day whose
                highest price is not over 0.5, or is that of two outcomes, has no favourite.
                Cumulative markets ("by <date>", "at least <x>"; ``ladder_view``) have no favourite
                option: a day's expectation is the market's midpoint, the narrowest option priced
                above 0.5 (the earliest date, the highest threshold), or "none of them" ("after
                March 31", "below 70%"). It is wrong when the range it stands for, between the options
                listed that day, leaves out y ("by March 31" is not wrong about March 8 while no option
                in between is listed); the price of y is that of its range: P(by March 8) - P(by
                February 28).
  2. impossible no_market_prices            the market has no daily prices
                several_answers             several options won and they are not a ladder ("what will
                                            pass?"): there is no single y
                market_opened_too_late      no price up to min_gap_days before that: no day can be T0
                answer_disagrees_with_market   the closing favourite is not y: a label to check, not a
                                            miss (stage questions already takes the market's answer)

Step select then takes the wrong day the market gave y the lowest price as T0 and its favourite as
y_hat; a market that was never wrong is ``expectation_right_throughout``. The favourite is by definition
the prevailing view. WorldReasoner's own question date (``question_start``) does not bound T0: it is the
release's evaluation setting, not ours.

``report`` records, about the chosen T0: the stretches the market was wrong, how many market days came
before T0 (a T0 in the first days of a thin market is worth a look), the gold key events
(``intermediate.events``) before and after T0 with their documents, and the rise of y's price within
``JUMP_DAYS`` of each key event after T0. The key events do not place T0: they are often the outcome
itself (the fight, the vote), not what moved the market.
"""

from datetime import date

from dataset_creation.datasets.worldreasoner import polymarket
from dataset_creation.schema import Case
from dataset_creation.stages.reference import markets, values
from dataset_creation.stages.reference.contract import Expectation, Found, found, impossible, still_open
from dataset_creation.stages.reference.markets import timeline
from utils.normalize import shift

QUESTION_FILTER = True   # some questions are about events nobody saw coming

# The numeric answers in a unit their question does not name (else: ``values.declared_unit``).
UNITS = {"worldreasoner/benchmark/q_finance_20260131_065_75efd641": 1e12}   # student loan debt: "1.8" (trillion dollars)
SEVERAL_SUM = 1.5   # outcome prices summing to more at close: several options won (not one answer)
JUMP_DAYS = 2   # the rise of y's price is measured from the day before a key event to this many days after it


def _stretches(days: list[str], wrong: set[str]) -> list[tuple[str, str]]:
    """The runs of consecutive timeline days that are wrong: [(first, last)]."""
    runs, start, prev = [], None, None
    for d in days:
        if d in wrong:
            start = start or d
            prev = d
        elif start:
            runs.append((start, prev))
            start = None
    if start:
        runs.append((start, prev))
    return runs


def _price_of(tl, option: str, day: str) -> float | None:
    """The price of ``option`` on the last timeline day up to ``day``."""
    p = None
    for d, _, _, ps in tl:
        if d > day:
            break
        p = ps.get(option, p)
    return p


def ladder_view(tl, options: list[str], y: str, how: str, start: str | None) -> list[tuple]:
    """The timeline of a cumulative market: [(day, expectation or None, its price, wrong, price of y's range)].

    The options go from the narrowest to the broadest (dates: early to late; "at least" thresholds:
    high to low), so their prices rise along them, and an option stands for the range between the
    listed option before it and itself. An option not listed yet that day is unknown, not zero."""
    steps, are_dates = polymarket.ladder(options, start)
    if how == "ladder_highest":
        steps = steps[::-1]
    beyond = ("after " if are_dates else "below " if how == "ladder_highest" else "above ") + steps[-1]
    at = steps.index(y)
    out = []
    for d, _, _, prices in tl:
        listed = [(i, prices[o]) for i, o in enumerate(steps) if o in prices]
        k = next((k for k, (_, p) in enumerate(listed) if p > 0.5), len(listed))
        first = listed[k - 1][0] + 1 if k else 0   # the range of the expectation: steps first .. last
        last, value, price = ((listed[k][0], steps[listed[k][0]], listed[k][1]) if k < len(listed) else
                              (len(steps), beyond, 1 - listed[-1][1]))
        if any(p == 0.5 for _, p in listed[:k]):   # exactly even: no expectation, like a tie
            value = None
        upto = next((p for i, p in listed if i >= at), 1.0)
        before = next((p for i, p in reversed(listed) if i < at), 0.0)
        out.append((d, value, price, value is not None and not first <= at <= last, max(0.0, upto - before)))
    return out


def market_view(case: Case, tl, y: str) -> list[tuple]:
    """The timeline as [(day, expectation or None: no favourite, its price, whether it is wrong, the price of y)]."""
    m = case.meta["market"]
    how = (m.get("resolved") or {}).get("how") or ""
    if how.startswith("ladder_"):
        return ladder_view(tl, case.options, y, how, m.get("start"))
    return [(d, f if p > markets.CLEAR else None, p, f is not None and p > markets.CLEAR and f != y, ps.get(y, 0.0)) for d, f, p, ps in tl]


def known(case: Case) -> str | None:
    m = case.meta.get("market") or {}
    if case.meta.get("origin") != "polymarket" or not m.get("prices") or not case.t1:
        return case.t1
    return markets.known_of(m["prices"], values.normalize(case.answer, case.answer_type, case.options), case.t1)


def earliest_outcome(case: Case) -> str | None:
    """The day the market opened. A news question has no such day: ``question_start`` is a simulated one."""
    return (case.meta.get("market") or {}).get("start")


def unit(case: Case) -> float:
    return UNITS.get(case.case_id) or values.declared_unit(case.question)


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    m = case.meta.get("market")
    if case.meta.get("origin") != "polymarket":
        return markets.matched(case, cfg)
    if m is None:
        return still_open()
    prices, slug = m.get("prices") or {}, m.get("slug")
    if not prices:
        return impossible("no_market_prices", market=slug)
    y = values.normalize(case.answer, case.answer_type, case.options)
    close = timeline(prices, "9999-12-31")[-1]   # the market's last day: it shows how it resolved
    close_sum = sum(close[3].values())
    info: dict = {"market": slug, "close": {"favourite": close[1], "price_sum": round(close_sum, 3)}}
    how = (m.get("resolved") or {}).get("how") or ""
    is_ladder = how.startswith("ladder_")
    if how == "several_answers":
        return impossible("several_answers", **info)
    tl = timeline(prices, shift(known(case), -int(cfg["min_gap_days"])))
    if not tl:
        return impossible("market_opened_too_late", **info)
    if not is_ladder and close_sum > SEVERAL_SUM:
        return impossible("several_answers", **info)
    if not is_ladder and close[1] is not None and close[1] != y:
        return impossible("answer_disagrees_with_market", **info)
    if is_ladder:
        info["ladder"] = how
    view = market_view(case, tl, y)
    out = []
    for (d, value, price, wrong, y_price), (_, _, _, listed) in zip(view, tl):
        out.append(Expectation(
            date=d, value=value, source="market", doc_id=f"polymarket/{slug}", kind="market", holder="Polymarket traders",
            quote=markets.quote(f"Polymarket ({slug})", d, listed, most=None if is_ladder else 4),
            probability=round(price, 4), y_probability=y_price, wrong=wrong))
    return found(out, daily=True, **info)


def report(case: Case, t0: str, days: list, cfg: dict) -> dict:
    if case.meta.get("origin") != "polymarket" or not (case.meta.get("market") or {}).get("prices"):
        return {}
    dates = [d.date for d in days]
    runs = _stretches(dates, {d.date for d in days if d.wrong})
    run = next(r for r in runs if r[0] <= t0 <= r[1])
    events = [e for e in (case.intermediate or {}).get("events") or []
              if e.get("is_key_event") and e.get("occurred") and e["occurred"] <= case.t1]
    pre = [e for e in events if e["occurred"] <= t0]
    post = [e for e in events if e["occurred"] > t0]
    y = case.meta["reference"]["y"]
    tl = timeline(case.meta["market"]["prices"], "9999-12-31")   # to its end: past the last day T0 can have
    righted = next((d for d, _, _, wrong, _ in market_view(case, tl, y) if d > t0 and not wrong), None)
    rises = []
    for e in post:
        before = _price_of(tl, y, shift(e["occurred"], -1))
        after = _price_of(tl, y, shift(e["occurred"], JUMP_DAYS))
        if before is not None and after is not None:
            rises.append(round(after - before, 3))
    return {"crossover": righted or case.t1,   # the first day after T0 the market was not wrong
            "days_from_market_start": dates.index(t0),
            "y_price_at_t0": round(next(d for d in days if d.date == t0).expectation.y_probability, 3),
            "wrong_stretches": len(runs),
            "stretch_days": (date.fromisoformat(run[1]) - date.fromisoformat(run[0])).days + 1,
            "key_events_pre": len(pre), "key_events_post": len(post),
            "key_event_docs_pre": sum(len(e.get("doc_ids") or []) for e in pre),
            "key_event_docs_post": sum(len(e.get("doc_ids") or []) for e in post),
            "y_price_rise_near_key_events": rises}
