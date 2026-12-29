"""The draw: N events of those that pass the rules, on which the crowd was wrong: only they can be cases of Task 2.

One rule, no quotas to set: **in turns**. The next question comes from the category that has fewest so far. In a
category, the kinds of question (``series_key``: the title without dates and numbers) used least come first, then a fixed
random order. So a category with many events, or a question asked every week, does not fill the set, and the counts of
all runs so far are taken into account: ten runs of 5 give the same questions as one of 50, from the same list.
A category without a fitting event left is passed over.

Wrong is what stage reference will say (``missed``): there is a day that can be T0, up to which a clear favourite (more likely
than all the other outcomes together) was wrong for some days in a row (``reference.wrong_days_in_a_row``), and on which its
price was at least ``MIN_FAVOURITE`` (reference.py). Three more rules on the day taken as T0:
  - people still traded: the favourite has a price on ``ACTIVE_DAYS`` of the last ``ACTIVE_OF`` days up to it. An old price
    nobody acted on is not what people expected;
  - the favourite has a name (not "Other"), as the outcome that won (events.py);
  - the two are not next to each other on a scale (``outcomes.neighbours``): that is nearly right, no miss to explain.
Before them, the day the outcome was known (``markets.known_of``) must be inside the period: the news that explains it starts that
day, and forecast-news ends with the period. The day the market closed says less: it can be days later (events.CLOSE_LATE).

Whether the miss can be explained, and whether two questions are about the same event, a person decides afterwards
(shared/question_checks.py). A question they leave out keeps its turn: a category with many of those does not get more.

A question drawn before that the rules of today leave out (``fits``) stays in drawn.jsonl, but is no case and does not count.

y decides which events are drawn. It is not used for anything after that.
"""

import hashlib
import time
from collections import Counter

from dataset_creation.datasets.common import series_key
from dataset_creation.datasets.polymarket import RAW
from dataset_creation.datasets.polymarket.events import SPORTS_DECISIONS, TAGS, answer_of, funnel, skipped
from dataset_creation.datasets.polymarket.outcomes import named, neighbours
from dataset_creation.datasets.polymarket.reference import MIN_FAVOURITE
from dataset_creation.external.expectations.polymarket import Client, event_prices
from dataset_creation.stages.reference import markets
from utils import console
from utils.io import append_jsonl, iter_appended
from utils.normalize import shift

ACTIVE_DAYS, ACTIVE_OF = 7, 10   # days with a price of the favourite, of the last days up to T0
#: The order between categories with as many questions: those whose events the news explains first.
ORDER = ("geopolitics", "politics", "finance", "tech", "culture", "science", "world", "other", SPORTS_DECISIONS, "crypto")
assert set(ORDER) == {*TAGS, "other", SPORTS_DECISIONS} - {"sports"}   # the rest of sports: never drawn (events.SKIP)


#: The reasons an event is not drawn that come after those of step select (``markets.missed``), in the order of the rules.
REASONS = ("no_price_of_the_outcome", "known_outside_the_period", "market_opened_too_late", "no_valid_t0", "no_prevailing_view", "expectation_right_throughout",
           "wrong_too_briefly", "t0_too_early", "weak_favourite", "not_traded_before_t0", "favourite_not_named", "nearly_right")


def why_not(event: dict, prices: dict[str, list], favourite: str, price: float, t0: str) -> str | None:
    """The rules on the wrong favourite of T0; None: it passes."""
    if price < MIN_FAVOURITE:   # only of a question drawn before under a lower minimum: step select leaves the others out
        return "weak_favourite"
    if sum(shift(t0, -ACTIVE_OF) < d <= t0 for d, _ in prices[favourite]) < ACTIVE_DAYS:
        return "not_traded_before_t0"
    if not named(favourite):
        return "favourite_not_named"
    if neighbours(answer_of(event), favourite, [o["label"] for o in event["outcomes"]]):
        return "nearly_right"
    return None


def fits(row: dict) -> bool:
    """Would a drawn event pass the rules on its kind, its outcomes and the favourite today?"""
    event, seen = row["event"], row["seen"]
    return (skipped(event) is None and named(answer_of(event))
            and why_not(event, row["prices"], seen["favourite"], seen["price"], seen["day"]) is None)


def _rows() -> list[dict]:
    path = RAW / "drawn.jsonl"
    return list(iter_appended(path)) if path.is_file() else []


def drawn() -> list[dict]:
    """The events drawn so far that fit, in order."""
    return [r for r in _rows() if fits(r)]


def missed(event: dict, prices: dict[str, list], cfg: dict, period: tuple[str, str]) -> tuple[bool, dict]:
    """(was the crowd wrong, what was seen: the days, and the favourite, its price and the day; or ``why`` not).
    ``period``: the days in which the outcome must have become known. ``cfg``: the options of stage reference; the day is the one its step select takes as T0 (``markets.missed``)."""
    answer = answer_of(event)
    if answer not in prices:
        return False, {"why": "no_price_of_the_outcome"}
    if not period[0] <= markets.known_of(prices, answer, event["closed"]) <= period[1]:
        return False, {"why": "known_outside_the_period"}
    top, days, why = markets.missed(prices, answer, event["closed"], cfg, strict=not event["one_market"], min_favourite=MIN_FAVOURITE)
    if top is None:
        return False, {"why": why}
    why = why_not(event, prices, top.value, top.support, top.date)
    if why:
        return False, {"why": why}
    return True, {"days": len(days), "wrong_days": sum(d.wrong for d in days), "favourite": top.value,
                  "price": top.support, "day": top.date}


class Prices:
    """The prices of the events looked at: from prices.jsonl, else from the API (and then kept there)."""

    def __init__(self):
        self.path, self.client = RAW / "prices.jsonl", Client(0.08, timeout=40)
        self.known = {r["event"]: r["prices"] for r in iter_appended(self.path)} if self.path.is_file() else {}
        self.fetched = self.failed = 0

    def of(self, event: dict) -> dict[str, list] | None:
        if event["id"] not in self.known:
            prices = event_prices(self.client, event)
            if prices is None:
                self.failed += 1
                return None
            append_jsonl(self.path, {"event": event["id"], "fetched": time.strftime("%Y-%m-%d"), "prices": prices})
            self.known[event["id"]] = prices
            self.fetched += 1
        return self.known[event["id"]]


def draw(events: list[dict], limit: int, taken: set[str], cfg: dict, period: tuple[str, str]) -> dict:
    """Adds ``limit`` events to drawn.jsonl; returns the counts. ``taken``: the Polymarket ids (of events and markets)
    that are cases of another dataset, or matched to one."""
    every = _rows()
    rows = [r for r in every if fits(r)]
    have = {r["event"]["id"] for r in every}
    asked = {(r["event"]["title"].lower(), r["event"]["closed"]) for r in rows}
    n_category = Counter(r["event"]["category"] for r in rows)
    n_series = Counter(series_key(r["event"]["title"]) for r in rows)
    elsewhere = {e["id"] for e in events if taken & {e["id"], *e["markets"]}}
    waiting: dict[str, list[dict]] = {c: [] for c in ORDER}
    for e in sorted(events, key=lambda e: hashlib.sha1(e["id"].encode()).hexdigest()):   # random, but the same in every run
        if e["id"] not in have | elsewhere:
            waiting[e["category"]].append(e)
    prices, seen, looked = Prices(), {}, 0

    def next_of(name: str) -> dict | None:
        """The first event of the category on which the crowd was wrong; fetches the prices of those before it."""
        nonlocal looked
        for e in sorted(waiting[name], key=lambda e: n_series[series_key(e["title"])]):   # stable: the random order within
            if e["id"] not in seen:
                own = prices.of(e)
                seen[e["id"]] = (False, {"why": "prices_not_read"}) if own is None else missed(e, own, cfg, period)
                looked += 1
                bar.show_note(f"{looked} events looked at")   # a question can take many events
            if seen[e["id"]][0] and (e["title"].lower(), e["closed"]) not in asked:
                return e
        return None

    bar = console.step_bar(limit, "questions drawn", unit="question")
    added, left = 0, set(ORDER)   # the categories that may have a fitting event
    while added < limit and left:
        name = min(left, key=lambda c: (n_category[c], ORDER.index(c)))
        event = next_of(name)
        if event is None:
            left.discard(name)
            continue
        append_jsonl(RAW / "drawn.jsonl", {"event": event, "seen": seen[event["id"]][1], "prices": prices.known[event["id"]],
                                           "drawn": time.strftime("%Y-%m-%d")})
        waiting[name].remove(event)
        asked.add((event["title"].lower(), event["closed"]))
        n_category[name] += 1
        n_series[series_key(event["title"])] += 1
        added += 1
        bar.update()
    bar.close()
    # of every event whose prices are known, those of the runs before too: how many pass the rules, not how many were asked for
    known = [e for e in events if e["id"] in prices.known and e["id"] not in elsewhere]
    results = [seen[e["id"]] if e["id"] in seen else missed(e, prices.known[e["id"]], cfg, period) for e in known]
    not_passed = Counter(s["why"] for good, s in results if not good)
    return {"asked_for": limit, "new": added, "total": len(rows) + added, "drawn_before_but_left_out": len(every) - len(rows),
            "in_another_dataset": len(elsewhere),
            "looked_at": looked, "prices_fetched": prices.fetched, "prices_not_read": prices.failed,
            "events_with_prices": len(known), "pass": sum(good for good, _ in results), "funnel": funnel(len(known), REASONS, not_passed),
            "categories": {c: n_category[c] for c in ORDER if n_category[c]}}
