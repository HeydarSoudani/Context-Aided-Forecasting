"""The draw: N events of those that pass the rules, on which the crowd was wrong: only they can be cases of Task 2.

One rule, no quotas to set: **in turns**. The next question comes from the category that has fewest so far. In a
category, the kinds of question (``series_key``: the title without dates and numbers) used least come first, then a fixed
random order. So a category with many events, or a question asked every week, does not fill the set, and the counts of
all runs so far are taken into account: ten runs of 5 give the same questions as one of 50, from the same list.
A category without a fitting event left is passed over.

Wrong is what stage reference will say (``missed``): there is a day that can be T0 with a clear favourite (more likely than
all the other outcomes together) that is not the outcome.

y decides which events are drawn. It is not used for anything after that.
"""

import hashlib
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from dataset_creation.datasets.common import series_key
from dataset_creation.datasets.polymarket import RAW
from dataset_creation.datasets.polymarket.events import TAGS
from dataset_creation.external.expectations.polymarket import DAY, Client, stamp
from dataset_creation.stages.reference import markets
from utils.io import append_jsonl, iter_appended
from utils.normalize import shift

MIN_PRICE_DAYS = 7   # days with a price, up to the last one that can be T0
#: The order between categories with as many questions: those whose events the news explains first.
ORDER = ("geopolitics", "politics", "finance", "tech", "culture", "science", "world", "other", "crypto", "sports")
assert set(ORDER) == {*TAGS, "other"}


def drawn() -> list[dict]:
    """The events drawn so far, in order."""
    path = RAW / "drawn.jsonl"
    return list(iter_appended(path)) if path.is_file() else []


def answer_of(event: dict) -> str:
    return next(o["label"] for o in event["outcomes"] if o["won"])


def fetch_prices(client: Client, event: dict, workers: int = 6) -> dict[str, list] | None:
    """{outcome: [[day, price], ...]}, every day the event was open; None when the API did not answer. The outcomes
    nobody traded are left out. Of the two outcomes of one market only the first is asked: the other is its complement."""
    asked = event["outcomes"][:1] if event["one_market"] else [o for o in event["outcomes"] if o["volume"] > 0 or o["won"]]

    def one(outcome: dict) -> tuple[dict[str, float], str]:
        return client.price_history(outcome["token"], stamp(event["start"]), stamp(event["closed"]) + DAY)
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(one, asked))
    if any(status == "error" for _, status in got):
        return None
    prices = {o["label"]: [list(p) for p in sorted(points.items())] for o, (points, _) in zip(asked, got) if points}
    if event["one_market"] and prices:
        first, second = (o["label"] for o in event["outcomes"])
        prices[second] = [[d, round(1 - p, 6)] for d, p in prices[first]]
    return prices


def missed(event: dict, prices: dict[str, list], cfg: dict) -> tuple[bool, dict]:
    """(was the crowd wrong, what was seen: the days, and the favourite, its price and the day; or ``why`` not).
    ``cfg``: the options of stage reference; the day is the one its step select takes as T0."""
    answer = answer_of(event)
    if answer not in prices:
        return False, {"why": "no_price_of_the_outcome"}
    last = shift(markets.known_of(prices, answer, event["closed"]), -int(cfg["min_gap_days"]))
    days = markets.from_prices(prices, answer, last, strict=not event["one_market"], clear=markets.CLEAR, doc_id="", source="", holder="").expectations
    if len(days) < MIN_PRICE_DAYS:
        return False, {"why": "few_days_with_prices"}
    against = [e for e in days if e.wrong]
    if not against:
        return False, {"why": "no_clear_wrong_favourite"}
    in_reach = [e for e in against if e.date >= shift(event["closed"], -int(cfg["days_before"]))]
    if not in_reach:
        return False, {"why": "wrong_too_early"}
    top = max(in_reach, key=lambda e: (-(e.y_probability or 0.0), e.date))
    return True, {"days": len(days), "wrong_days": len(against), "favourite": top.value, "price": top.probability, "day": top.date}


class Prices:
    """The prices of the events looked at: from prices.jsonl, else from the API (and then kept there)."""

    def __init__(self):
        self.path, self.client = RAW / "prices.jsonl", Client(0.08, timeout=40)
        self.known = {r["event"]: r["prices"] for r in iter_appended(self.path)} if self.path.is_file() else {}
        self.fetched = self.failed = 0

    def of(self, event: dict) -> dict[str, list] | None:
        if event["id"] not in self.known:
            prices = fetch_prices(self.client, event)
            if prices is None:
                self.failed += 1
                return None
            append_jsonl(self.path, {"event": event["id"], "fetched": time.strftime("%Y-%m-%d"), "prices": prices})
            self.known[event["id"]] = prices
            self.fetched += 1
        return self.known[event["id"]]


def draw(events: list[dict], limit: int, taken: set[str], cfg: dict, say) -> dict:
    """Adds ``limit`` events to drawn.jsonl; returns the counts. ``taken``: the Polymarket ids (of events and markets)
    that are cases of another dataset, or matched to one."""
    rows = drawn()
    have = {r["event"]["id"] for r in rows}
    asked = {(r["event"]["title"].lower(), r["event"]["closed"]) for r in rows}
    n_category = Counter(r["event"]["category"] for r in rows)
    n_series = Counter(series_key(r["event"]["title"]) for r in rows)
    elsewhere = {e["id"] for e in events if taken & {e["id"], *e["markets"]}}
    waiting: dict[str, list[dict]] = {c: [] for c in ORDER}
    for e in sorted(events, key=lambda e: hashlib.sha1(e["id"].encode()).hexdigest()):   # random, but the same in every run
        if e["id"] not in have | elsewhere:
            waiting[e["category"]].append(e)
    prices, seen, skipped, looked = Prices(), {}, Counter(), 0

    def next_of(name: str) -> dict | None:
        """The first event of the category on which the crowd was wrong; fetches the prices of those before it."""
        nonlocal looked
        for e in sorted(waiting[name], key=lambda e: n_series[series_key(e["title"])]):   # stable: the random order within
            if e["id"] not in seen:
                own = prices.of(e)
                seen[e["id"]] = (False, {"why": "prices_not_read"}) if own is None else missed(e, own, cfg)
                looked += 1
                if looked % 25 == 0:
                    say(f"prices of {looked} events looked at, {added}/{limit} questions drawn")
                if not seen[e["id"]][0]:
                    skipped[seen[e["id"]][1]["why"]] += 1
            if seen[e["id"]][0] and (e["title"].lower(), e["closed"]) not in asked:
                return e
        return None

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
    return {"asked_for": limit, "new": added, "total": len(rows) + added, "in_another_dataset": len(elsewhere),
            "looked_at": looked, "prices_fetched": prices.fetched, "prices_not_read": prices.failed, "not_drawn": dict(skipped.most_common()),
            "categories": {c: n_category[c] for c in ORDER if n_category[c]}}
