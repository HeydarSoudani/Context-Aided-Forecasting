"""The closed events of Polymarket that can be a question: the list (``retrieve``) and the rules on it (``reject``, ``skipped``).

The rules need only the list, no prices, so they are cheap:
  - one market with two outcomes, or outcomes that exclude each other (Polymarket's ``negRisk``); not a ladder of
    deadlines ("by March?", "by April?") nor the side markets of a match, of which several can come true;
  - exactly one outcome won (a market can also end 50-50);
  - open for more than a week, so that there was an expectation to be wrong;
  - at least ``MIN_VOLUME`` dollars traded, so that the price means something;
  - closed inside the period, or up to ``CLOSE_LATE`` days after it: a market can close days after its outcome was known. That day must
    be inside the period; it needs the prices, so the draw checks it (draw.py);
  - the outcome that won has a name: not "Other" or "None" (outcomes.py). There is nothing specific to explain in those;
  - not of a kind whose outcome the news before it hardly explains (``SKIP``): sports, counts of posts, margins and
    turnout of elections, price levels. By tag, and by title for the events without the tag. Binary questions stay. Of sports,
    the decisions off the field stay (``DECISIONS``: transfers, coaches, retirements, bans, sales), as a category of their own.

The last three are applied when the list is read, so changing them does not list the days again. The kinds of ``SKIP`` are a cheap first
pass: whether a miss can be explained is asked of every drawn question (shared/question_checks.py).

Polymarket lists events by their deadline, not by the day they closed. An event can close long before its deadline
("Khamenei out in 2026?" closed on March 1), and those are often the surprises, so the deadlines up to ``REACH``
days after the period are listed too.
"""

import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from dataset_creation.datasets.polymarket import RAW
from dataset_creation.datasets.polymarket.outcomes import named
from dataset_creation.external.expectations.polymarket import INDEX_VOLUME, Client, slim
from utils import console
from utils.io import write_gzip
from utils.normalize import decode_json, shift

MIN_VOLUME = INDEX_VOLUME
MIN_DAYS = 8       # open for more than a week
CLOSE_LATE = 30    # days after the period an event may close: its outcome can have been known inside it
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

#: The kinds of event that are no question for us: {reason: (tags, pattern of the title)}. One of the two is enough.
SKIP = {
    "sports": (
        TAGS["sports"] | {"nba", "nba-finals", "nfl", "nhl", "mlb", "ufc", "soccer", "basketball", "football", "baseball", "tennis", "golf",
                          "cycling", "tour-de-france", "2026-fifa-world-cup", "fifa-world-cup"},
        r"\b(world cup|nba|nfl|nhl|mlb|ufc|fifa|olympics?|super bowl|summer league|tour de france)\b"),
    "post_counts": ({"tweets-markets"}, r"# (of )?(\w+ )*(posts|tweets|views)\b"),
    "election_margins": ({"margin-of-victory", "turnout", "vote-share"}, r"margin of victory|vote share|\bturnout\b|over/under"),
    "price_levels": (
        {"crypto-prices", "stock-prices", "hit-price", "up-or-down", "derivatives"},
        r"\bup or down\b|\bcloses? (week|above|below|at)\b|\bsettle (at|above|below|over|under)\b|\ball[- ]time high\b|\bderivative\b|^nothing ever happens"),
}

#: The category of the sports events that stay: somebody decides, and the news says why. By title; the single matches never.
SPORTS_DECISIONS = "sports_decisions"
DECISIONS = re.compile(
    r"\bnext\b.*\b(coach|manager|team|club|contract)\b(?! of the year)|\b(coach|manager)\b.*\b(fired|sacked|out)\b|(?<!come )\bout as\b"
    r"|\bwhere will\b.*\b(play|sign|transfer|traded)\b|\bwhich (team|club|league) will\b.*\b(join|play|sign)\b"
    r"|\b(be|is|gets?) traded\b|\btraded (before|by|this)\b|\bwill the .* trade\b|\btransfer to\b|\bsign with\b|\bleave\b"
    r"|\bretire(s|ment)?\b|\bbanned\b|\bban or suspend\b|\bsuspended\b|\brelocated\b"
    r"|\bsold (by|before)\b|\bsale announced\b|\bbuy a sports team\b|\bnew\b.*\bowner\b", re.IGNORECASE)
_MATCH = re.compile(r"\bvs\b", re.IGNORECASE)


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


def _is(kind: str, event: dict) -> bool:
    tags, title = SKIP[kind]
    return bool(tags & set(event["tags"]) or re.search(title, event["title"], re.IGNORECASE))


def sports_decision(event: dict) -> bool:
    """Is it an event of sports on a decision off the field (``DECISIONS``)?"""
    return (_is("sports", event) and "games" not in event["tags"] and _MATCH.search(event["title"]) is None
            and DECISIONS.search(event["title"]) is not None)


def skipped(event: dict) -> str | None:
    """The kind of ``SKIP`` an event is of; None when it is of none, or a decision of sports."""
    return next((kind for kind in SKIP if _is(kind, event) and not (kind == "sports" and sports_decision(event))), None)


#: The reasons an event is no question, in the order the rules are applied: the first that holds is the one counted.
REASONS = ("incomplete", "open_a_week_or_less", "little_traded", "outcomes_not_exclusive", "outcomes_not_distinct", "no_single_winner",
           "closed_outside_the_period", *SKIP, "answer_not_named")


def answer_of(event: dict) -> str:
    return next(o["label"] for o in event["outcomes"] if o["won"])


def funnel(n: int, reasons: tuple[str, ...], out: dict[str, int]) -> list[dict]:
    """What is left of ``n`` events after each rule: [{rule, out, left}]. Rules that left nothing out are not listed."""
    rows = []
    for reason in [*reasons, *(r for r in out if r not in reasons)]:
        if out.get(reason):
            n -= out[reason]
            rows.append({"rule": reason, "out": out[reason], "left": n})
    return rows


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


def retrieve(period: tuple[str, str], workers: int = 4) -> tuple[list[dict], dict]:
    """(the events that pass the rules and closed inside ``period`` or up to ``CLOSE_LATE`` days after it, the counts). A day listed before is not asked
    again, unless it was too recent then (``_done``)."""
    first, last = period
    today = date.today().isoformat()
    days, d = [], first
    while d <= min(shift(last, REACH), shift(today, REACH)):
        days.append(d)
        d = shift(d, 1)
    todo = [d for d in days if not _done(d, today)]
    client = Client(0.1, timeout=60)
    if todo:
        with console.step_bar(len(todo), "closed events: deadlines", unit="day") as bar, ThreadPoolExecutor(workers) as pool:
            def one(d: str) -> None:
                _list_day(client, d)
                bar.update()
            list(pool.map(one, todo))   # list: an error in a worker is raised here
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
            if not first <= event["closed"] <= shift(last, CLOSE_LATE) or event["start"] > last:
                reason = "closed_outside_the_period"
            else:
                reason = skipped(event) or (None if named(answer_of(event)) else "answer_not_named")
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
            else:
                # set here, not in the files of the days: a change of DECISIONS does not list them again
                out[event["id"]] = {**event, "category": SPORTS_DECISIONS} if sports_decision(event) else event
    counts["rejected"] = dict(sorted(rejected.items(), key=lambda kv: -kv[1]))
    counts["funnel"] = funnel(counts["listed"], REASONS, rejected)
    counts["passed"] = len(out)
    return list(out.values()), counts
