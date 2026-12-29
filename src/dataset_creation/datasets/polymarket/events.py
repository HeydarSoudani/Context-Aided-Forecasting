"""The closed events of Polymarket that can be a question: the list (``retrieve``) and the rules on it (``reject``).

The rules need only the list, no prices, so they are cheap:
  - one market with two outcomes, or outcomes that exclude each other (Polymarket's ``negRisk``); not a ladder of
    deadlines ("by March?", "by April?") nor the side markets of a match, of which several can come true;
  - exactly one outcome won (a market can also end 50-50);
  - open for more than a week, so that there was an expectation to be wrong;
  - at least ``MIN_VOLUME`` dollars traded, so that the price means something;
  - closed inside the period.

Polymarket lists events by their deadline, not by the day they closed. An event can close long before its deadline
("Khamenei out in 2026?" closed on March 1), and those are often the surprises, so the deadlines up to ``REACH``
days after the period are listed too.
"""

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from dataset_creation.datasets.polymarket import RAW
from dataset_creation.external.expectations.polymarket import INDEX_VOLUME, Client, slim
from utils.io import write_gzip
from utils.normalize import decode_json, shift

MIN_VOLUME = INDEX_VOLUME
MIN_DAYS = 8       # open for more than a week
REACH = 184        # days after the period: to the end of the year, for a period that ends in summer
RULES = {"min_volume": MIN_VOLUME, "min_days": MIN_DAYS, "version": 1}   # a day listed under other rules is listed again

#: Our category of an event: the first with one of its tags. The specific ones come first: most events have several tags.
TAGS = {
    "sports": {"sports", "esports", "games"},
    "crypto": {"crypto", "crypto-prices", "bitcoin", "ethereum"},
    "finance": {"finance", "economy", "business", "earnings", "equities", "commodities", "fed", "macro-indicators"},
    "geopolitics": {"geopolitics", "middle-east", "ukraine"},
    "tech": {"tech", "ai", "big-tech"},
    "science": {"science", "climate-science", "weather", "climate", "health"},
    "politics": {"politics", "elections"},
    "culture": {"pop-culture", "culture", "music", "movies", "awards", "celebrities"},
    "world": {"world"},
}


def category(tags: list[str]) -> str:
    return next((name for name, own in TAGS.items() if own & set(tags)), "other")


def slim_event(event: dict) -> dict:
    """What is kept of an event of the API: ``slim`` of the client, and what the rules and the case need."""
    members = event.get("markets") or []
    out = slim(event)
    names = [o["label"] for o in out["outcomes"]]
    single = len(members) == 1
    if single and names == ["Yes", "No"]:   # the market's own wording: the event's title can be shorter
        out["title"] = (members[0].get("question") or out["title"]).strip()
        out["description"] = (members[0].get("description") or out["description"]).strip()
    # an event of several markets of which ``slim`` kept the main one ("A vs. B") has the outcomes of one market
    one_market = single or (len(names) == 2 and len(members) > 1
                            and any(set(decode_json(m.get("outcomes")) or []) == set(names) for m in members))
    tags = [t.get("slug") for t in event.get("tags") or []]
    return {**out, "volume": float(event.get("volume") or 0), "exclusive": one_market or bool(event.get("negRisk")),
            "one_market": one_market, "category": category(tags), "tags": tags,
            "markets": [m["conditionId"] for m in members if m.get("conditionId")]}


def reject(event: dict) -> str | None:
    """Why an event cannot be a question; None when it can. The period is checked by ``retrieve``."""
    labels = [o["label"] for o in event["outcomes"]]
    if not event["title"] or not event["start"] or not event["closed"]:
        return "incomplete"
    if (date.fromisoformat(event["closed"]) - date.fromisoformat(event["start"])).days < MIN_DAYS:
        return "open_a_week_or_less"
    if event["volume"] < MIN_VOLUME:
        return "little_traded"
    if len(labels) < 2 or not event["exclusive"]:
        return "outcomes_not_exclusive"
    if len(set(labels)) < len(labels) or not all(labels):
        return "outcomes_not_distinct"
    if sum(o["won"] for o in event["outcomes"]) != 1:
        return "no_single_winner"
    return None


def _file(day_: str):
    return RAW / "events" / f"{day_}.json.gz"


def _read(day_: str) -> dict | None:
    if not _file(day_).is_file():
        return None
    with gzip.open(_file(day_), "rt", encoding="utf-8") as f:
        found = json.load(f)
    return found if found["rules"] == RULES else None


def _done(day_: str, today: str) -> bool:
    """Listed today, or more than a week after the deadline: before that, more of its events may close."""
    found = _read(day_)
    return found is not None and (found["on"] == today or found["on"] > shift(day_, 7))


def _list_day(client: Client, day_: str) -> None:
    """The events whose deadline is ``day_``. A day the API does not give whole is not written: it is
    asked again by the next run."""
    found = client.closed_events(day_)
    if found is None:
        return
    kept, rejected = [], {}
    for event in map(slim_event, found):
        reason = reject(event)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            kept.append(event)
    write_gzip(_file(day_), json.dumps({"rules": RULES, "on": date.today().isoformat(), "listed": len(found), "rejected": rejected,
                                        "events": kept}, ensure_ascii=False))


def retrieve(period: tuple[str, str], say, workers: int = 4) -> tuple[list[dict], dict]:
    """(the events that pass the rules and closed inside ``period``, the counts). A day listed before is not asked
    again, unless it was too recent then (``_done``)."""
    first, last = period
    today = date.today().isoformat()
    days, d = [], first
    while d <= min(shift(last, REACH), shift(today, REACH)):
        days.append(d)
        d = shift(d, 1)
    todo = [d for d in days if not _done(d, today)]
    client = Client(0.1, timeout=60)
    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(lambda d: _list_day(client, d), todo), 1):
            if n % 25 == 0:
                say(f"events listed for {n}/{len(todo)} days")
    out, counts, rejected = {}, {"days": len(days), "days_not_read": 0, "listed": 0}, {}
    for d in days:
        found = _read(d)
        if found is None:
            counts["days_not_read"] += 1
            continue
        counts["listed"] += found["listed"]
        for reason, n in found["rejected"].items():
            rejected[reason] = rejected.get(reason, 0) + n
        for event in found["events"]:
            if first <= event["closed"] <= last:
                out[event["id"]] = event
            else:
                rejected["closed_outside_the_period"] = rejected.get("closed_outside_the_period", 0) + 1
    counts["rejected"] = dict(sorted(rejected.items(), key=lambda kv: -kv[1]))
    counts["passed"] = len(out)
    return list(out.values()), counts
