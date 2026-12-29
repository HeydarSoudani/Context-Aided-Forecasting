"""Polymarket events matched to questions of any dataset: their outcomes and daily prices.

``index`` saves the list of closed events, day by day of their end (index/<day>.jsonl.gz: titles and
outcomes), in which matches.py looks for matches: far fewer requests than a search per question. ``fetch`` saves the events the matches name
(data_raw/expectations/polymarket/events.jsonl) and the daily prices of the outcomes they need
(prices.jsonl). An outcome is known by its label: the group title in an event of several yes/no
markets (its price is that of "yes"), the outcome's name in an event of one market.
``event_prices``: every outcome of one event, for the datasets whose questions are markets (Polymarket, Forecast-Dojo).
(The 88 questions WorldReasoner took from Polymarket are fetched by its own step complete, with the
``Client`` of this module: the one place that knows Polymarket's APIs.)
"""

import gzip
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

from dataset_creation.external.expectations import ROOT
from utils import console
from utils.io import append_jsonl, iter_appended, write_gzip
from utils.normalize import day, decode_json
from utils.web import USER_AGENT, Throttle, fetch as get

OUT = ROOT / "polymarket"
GAMMA = "https://gamma-api.polymarket.com"
PRICES = "https://data-api.polymarket.com/v2/prices-history"
SPAN_DAYS, DAY = 15, 86400   # the longest span one price request may ask for
INDEX_VOLUME = 10000   # dollars traded at least, for an event to be listed
PAGE = 100


def slim(event: dict) -> dict:
    """What is kept of an event: {id, slug, title, description, start, closed, outcomes: [{label, token, volume, won}],
    one_market: its outcomes are those of a single market}."""
    members = event.get("markets") or []
    title = (event.get("title") or "").strip()
    # "A vs. B" with side markets (method, rounds): the event is its main market, whose outcomes are A and B
    main = [m for m in members if (m.get("question") or "").strip() == title and set(decode_json(m.get("outcomes")) or []) != {"Yes", "No"}]
    if len(main) == 1:
        members = main
    outcomes = []
    for m in members:
        names, tokens = decode_json(m.get("outcomes")) or [], decode_json(m.get("clobTokenIds")) or []
        last = decode_json(m.get("outcomePrices")) or []
        if len(members) > 1 and names[:1] != ["Yes"]:
            continue   # a side market with outcomes of its own
        rows = list(zip(names, tokens, last if len(last) == len(names) else [None] * len(names)))
        for name, token, price in rows if len(members) == 1 else rows[:1]:
            outcomes.append({"label": name if len(members) == 1 else (m.get("groupItemTitle") or m.get("question") or "").strip(),
                             "token": token, "volume": float(m.get("volume") or 0),
                             "won": price is not None and float(price) > 0.95})
    closed = event.get("closedTime") or max((m.get("closedTime") or "" for m in members), default="") or event.get("endDate")
    return {"id": str(event["id"]), "slug": event.get("slug"), "title": title,
            "description": (event.get("description") or "").strip(), "start": day(event.get("startDate")),
            "closed": day(closed), "outcomes": outcomes, "one_market": len(members) == 1}


class Client:
    """Polymarket's public APIs. Requests from several threads, one session each, under one throttle."""

    def __init__(self, interval: float, timeout: int = 20):
        self.throttle, self.timeout, self.local, self.failed = Throttle(interval), timeout, threading.local(), 0

    def ask(self, url: str, **params) -> tuple[object, str]:
        """(the JSON answer or None, status): ``ok``; ``gone`` (Polymarket answered: no such thing);
        ``error`` (it did not answer: worth another run)."""
        import requests
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers["User-Agent"] = USER_AGENT
        r, status = get(self.local.session, url, self.throttle, timeout=self.timeout, params=params or None)
        if r is None:
            self.failed += status == "error"
            return None, status
        try:
            return r.json(), "ok"
        except ValueError:
            self.failed += 1
            return None, "error"

    def json(self, url: str, **params):
        return self.ask(url, **params)[0]

    def closed_events(self, day_: str) -> list[dict] | None:
        """The closed events whose deadline is ``day_``, with at least ``INDEX_VOLUME`` dollars traded, as the API gives
        them. None when it does not give them all: the day is worth another run."""
        rows: list[dict] = []
        while True:
            page = self.json(f"{GAMMA}/events", closed="true", end_date_min=f"{day_}T00:00:00Z", end_date_max=f"{day_}T23:59:59Z",
                             limit=PAGE, offset=len(rows), volume_min=INDEX_VOLUME, order="id", ascending="true")
            if page is None:
                return None
            rows += page
            if len(page) < PAGE:
                return rows

    def price_history(self, token: str, start: int, end: int) -> tuple[dict[str, float], str]:
        """The daily price of one outcome token from ``start`` to ``end`` (Unix seconds), asked in spans of
        SPAN_DAYS: ({day: price}, status). A status other than ``ok`` is that of the span the API did
        not give; the days before it are returned.

        Of a market that has closed the API ends every reply with a point that is no price: how it ended (0 or 1), dated the
        day after the last price of the span, with ``resolution_seconds`` 0. It is left out: in the middle of a market's life
        it would give the outcome away."""
        points: dict[str, float] = {}
        for first in range(start, end, SPAN_DAYS * DAY):
            got, status = self.ask(PRICES, tokenId=token, start=first, end=min(first + SPAN_DAYS * DAY, end), bucketSeconds=DAY)
            if got is None:
                return points, status
            for p in got.get("data") or []:
                if p.get("resolution_seconds") == 0:
                    continue
                points[datetime.fromtimestamp(p["timestamp"], timezone.utc).date().isoformat()] = p["price"]
        return points, "ok"


def stamp(d: str) -> int:
    """A day as Unix seconds (UTC midnight)."""
    return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp())


def event_prices(client: Client, event: dict, workers: int = 6) -> dict[str, list] | None:
    """{outcome: [[day, price], ...]} of an event (``slim``), every day it was open; None when the API did not answer. The
    outcomes nobody traded are left out. Of the two outcomes of one market only the first is asked: the other is its complement."""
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


@lru_cache(maxsize=1)
def events() -> dict[str, dict]:
    path = OUT / "events.jsonl"
    return {r["id"]: r for r in iter_appended(path)} if path.is_file() else {}


@lru_cache(maxsize=1)
def prices() -> dict[tuple[str, str], list]:
    """(event id, label) -> [[day, price], ...]"""
    path = OUT / "prices.jsonl"
    return {(r["event"], r["label"]): r["prices"] for r in iter_appended(path)} if path.is_file() else {}


def index(first: str, last: str, say, workers: int = 3) -> list[dict]:
    """The closed events that ended from ``first`` to ``last``: the days not listed yet are fetched. An event is
    {id, title, start, closed, volume, won: [labels]}."""
    folder, client = OUT / "index", Client(0.25)
    folder.mkdir(parents=True, exist_ok=True)
    days = [(date.fromisoformat(first) + timedelta(days=i)).isoformat()
            for i in range((date.fromisoformat(last) - date.fromisoformat(first)).days + 1)]

    def one(day_: str) -> None:
        found = client.closed_events(day_)
        if found is None:
            return   # not written: asked again next time
        rows = []
        for e in found:
            if e.get("markets"):
                x = slim(e)
                rows.append({"id": x["id"], "title": x["title"], "start": x["start"], "closed": x["closed"],
                             "volume": float(e.get("volume") or 0), "won": [o["label"] for o in x["outcomes"] if o["won"]]})
        write_gzip(folder / f"{day_}.jsonl.gz", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    todo = [d for d in days if not (folder / f"{d}.jsonl.gz").is_file()]
    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, todo), 1):
            if n % 25 == 0:
                say(f"events listed for {n}/{len(todo)} days")
    out, missing = [], 0
    for d in days:
        path = folder / f"{d}.jsonl.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                out += [json.loads(line) for line in f]
        else:
            missing += 1
    say(f"{len(out):,} events that ended {first} .. {last}" + (f"; {missing} days not read: run again" if missing else ""))
    return out


def labels_of(match: dict, event: dict) -> list[str]:
    """The outcomes whose prices a match needs."""
    if match["options"] == "all":
        # every traded one: the favourite of a day can be any of them
        return list(dict.fromkeys(o["label"] for o in event["outcomes"] if o["volume"] > 0 or o["won"]))
    return [label for labels in match["options"].values() if labels != "rest" for label in labels]


def fetch(matches: list[dict], say, workers: int = 6) -> dict:
    """The events and prices of ``matches`` not there yet."""
    client, counts = Client(0.08), defaultdict(int)
    new = [eid for eid in dict.fromkeys(str(m["event"]) for m in matches) if eid not in events()]
    with console.step_bar(len(new), "polymarket: events", unit="event") as bar:
        for eid in new:
            found = client.json(f"{GAMMA}/events/{eid}")
            bar.update(1)
            if not found:
                say(f"polymarket event {eid} not read")
                counts["failed"] += 1
                continue
            append_jsonl(OUT / "events.jsonl", slim(found))
            counts["events"] += 1
    events.cache_clear()

    def one(item: tuple[dict, dict]) -> tuple[dict, dict, dict | None]:
        event, outcome = item
        points, status = client.price_history(outcome["token"], stamp(event["start"]), stamp(event["closed"]) + DAY)
        return event, outcome, points if status == "ok" else None

    todo = {}
    for match in matches:
        event = events().get(str(match["event"]))
        if event is None or not event["start"] or not event["closed"]:
            continue
        by_label = {o["label"]: o for o in event["outcomes"]}
        for label in labels_of(match, event):
            if label not in by_label:
                say(f"{match['case']}: event {event['id']} has no outcome {label!r}")
                counts["no_such_outcome"] += 1
            elif (event["id"], label) not in prices():
                todo[(event["id"], label)] = (event, by_label[label])
    bar = console.step_bar(len(todo), "polymarket: daily prices", unit="outcome")
    with bar, ThreadPoolExecutor(workers) as pool:
        for event, outcome, points in pool.map(one, todo.values()):
            bar.update(1)
            if points is None:
                counts["failed"] += 1
                continue
            append_jsonl(OUT / "prices.jsonl", {"event": event["id"], "label": outcome["label"], "fetched": time.strftime("%Y-%m-%d"),
                                                "prices": sorted(points.items())})
            counts["prices"] += 1
    prices.cache_clear()
    return dict(counts)
