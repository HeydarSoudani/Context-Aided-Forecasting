"""The wording and the daily prices of WorldReasoner's 88 Polymarket questions, which the release withholds.

Their ids carry the Polymarket market (condition) id (72 single markets) or event id (16
multi-outcome events). ``fetch`` gets the wording from Polymarket's public Gamma API into
data_raw/worldreasoner/recovered/markets.jsonl; ``fetch_prices`` the daily price of every outcome
over the market's life from its data API into prices.jsonl (one row per outcome token). ``apply``
fills the question, the criteria (the market's description) and the options (its outcomes) of the
cases, marks them ``meta.hydrated_from = "polymarket"``, and puts the prices in
``meta.market.prices``: {option: [[day, price], ...]}. A price is the market's probability of the
option that day; stage reference takes it as y_hat (kind market).

An outcome's token: a single market has one per outcome, in the order of its outcomes; an event is a
group of yes/no markets, one per outcome, and the outcome's price is that of its market's "yes".
"""

from collections import defaultdict

from dataset_creation.datasets.common import day, decode_json
from dataset_creation.datasets.worldreasoner import OUT
from dataset_creation.pipeline import console
from dataset_creation.recovery.web import USER_AGENT, Throttle, fetch as get
from dataset_creation.schema import Case
from utils.io import append_jsonl, iter_jsonl

GAMMA = "https://gamma-api.polymarket.com/markets"
PRICES = "https://data-api.polymarket.com/v2/prices-history"   # the CLOB prices-history was retired in 2026
PRICE_SPAN_DAYS = 15   # the longest span one request may ask for
DAY = 86400
EVENTS = "https://gamma-api.polymarket.com/events"
MARKET_FIELDS = ("question", "description", "outcomes", "startDate", "endDate", "closedTime", "slug", "clobTokenIds")


def market_id(question_id: str) -> str | None:
    """The Polymarket condition id of a question id "polymarket_0x...", else None."""
    return question_id.split("_", 1)[1] if question_id.startswith("polymarket_0x") else None


def event_id(question_id: str) -> str | None:
    """The Polymarket event id of a question id "polymarket_event_<n>", else None."""
    prefix = "polymarket_event_"
    return question_id[len(prefix):] if question_id.startswith(prefix) else None


def _event_row(event: dict) -> dict:
    """A multi-outcome event in the shape of a market: its title is the question and the
    names of its markets are the outcomes."""
    members = event.get("markets") or []
    return {"question": event.get("title"), "description": event.get("description"),
            "outcomes": [m.get("groupItemTitle") or m.get("question") for m in members],
            "startDate": event.get("startDate"), "endDate": event.get("endDate"),
            "closedTime": event.get("closedTime") or max((m.get("closedTime") or "" for m in members), default=None),
            "slug": event.get("slug"), "clobTokenIds": [m.get("clobTokenIds") for m in members]}


def markets() -> dict[str, dict]:
    """question id -> the market as fetched."""
    path = OUT / "markets.jsonl"
    return {r["question_id"]: r for r in iter_jsonl(path)} if path.is_file() else {}


def fetch(question_ids: list[str], interval: float = 0.5) -> dict:
    """Fetch the markets not fetched yet; returns counts. ``failed``: Polymarket did not answer
    (worth another run); ``not_found``: it answered and has no such market."""
    import requests

    have, session, counts = markets(), requests.Session(), defaultdict(int)
    session.headers["User-Agent"] = USER_AGENT
    throttle = Throttle(interval)

    def ask(url: str, **params):
        """(the JSON answer or None, whether Polymarket answered)."""
        r, status = get(session, url, throttle, params=params or None)
        try:
            return (r.json() if r is not None else None), status != "error"
        except ValueError:
            return None, False

    def one(qid: str) -> str:
        """Fetch one question; returns what happened to it."""
        cid, eid = market_id(qid), event_id(qid)
        if eid is not None:
            event, answered = ask(f"{EVENTS}/{eid}")
            if not isinstance(event, dict) or not event.get("title"):
                return "not_found" if answered else "failed"
            append_jsonl(OUT / "markets.jsonl", {"question_id": qid, "kind": "event", **_event_row(event)})
            return "fetched"
        rows, answered = ask(GAMMA, condition_ids=cid, closed="true")
        if not rows and answered:  # a market still open is not returned with closed=true
            rows, answered = ask(GAMMA, condition_ids=cid)
        market = next((m for m in rows or [] if (m.get("conditionId") or "").lower() == cid.lower()), None)
        if market is None:
            return "not_found" if answered else "failed"
        append_jsonl(OUT / "markets.jsonl", {"question_id": qid, **{k: market.get(k) for k in MARKET_FIELDS}})
        return "fetched"

    todo = []
    for qid in question_ids:
        if market_id(qid) is None and event_id(qid) is None:
            counts["not_a_polymarket_id"] += 1
        elif qid in have:
            counts["already_done"] += 1
        else:
            todo.append(qid)
    _run(todo, one, counts, "Polymarket questions", "question")
    return dict(counts)


def _run(todo: list, one, counts: defaultdict, label: str, unit: str) -> None:
    """``one`` over ``todo`` under a bar whose note shows ``counts``; ``one`` may return the count
    to add one to. No bar when there is nothing to do."""
    if not todo:
        return
    bar = console.step_bar(len(todo), label, unit=unit)
    for item in todo:
        what = one(item)
        if what:
            counts[what] += 1
        bar.note = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        bar.update()
    bar.close()


def outcome_tokens(market: dict) -> list[tuple[str, str]]:
    """(option, token id) of every outcome of a fetched market or event."""
    options = decode_json(market.get("outcomes"))
    tokens = decode_json(market.get("clobTokenIds"))
    if not isinstance(options, list) or not isinstance(tokens, list):
        return []
    if market.get("kind") == "event":   # one yes/no market per outcome: its "yes" token
        yes = [(decode_json(t) or [None])[0] if t else None for t in tokens]
        return [(str(o), str(t)) for o, t in zip(options, yes) if t]
    return [(str(o), str(t)) for o, t in zip(options, tokens) if t]


def prices() -> dict[str, dict[str, list]]:
    """question id -> {option: [[day, price], ...]} of what fetch_prices got."""
    path = OUT / "prices.jsonl"
    out: dict[str, dict[str, list]] = defaultdict(dict)
    if path.is_file():
        for r in iter_jsonl(path):
            out[r["question_id"]][r["option"]] = r["prices"]
    return dict(out)


def _span(market: dict) -> tuple[int, int] | None:
    from datetime import datetime, timezone

    def ts(value) -> int | None:
        d = day(value)
        return int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()) if d else None
    start, end = ts(market.get("startDate")), ts(market.get("closedTime")) or ts(market.get("endDate"))
    return (start, end + DAY) if start and end and end >= start else None


def fetch_prices(question_ids: list[str], interval: float = 0.3) -> dict:
    """The daily prices of the outcomes not fetched yet, over each market's life (start to close), in
    spans of PRICE_SPAN_DAYS. Returns counts; ``failed``: the API did not answer (worth another run)."""
    import requests
    from datetime import datetime, timezone

    have = {(r["question_id"], r["token_id"]) for r in iter_jsonl(OUT / "prices.jsonl")} \
        if (OUT / "prices.jsonl").is_file() else set()
    fetched, session, counts = markets(), requests.Session(), defaultdict(int)
    session.headers["User-Agent"] = USER_AGENT
    throttle = Throttle(interval)

    def one(qid: str, outcomes: list[tuple[str, str]], span: tuple[int, int]) -> None:
        """Fetch the prices of the outcomes of one question not fetched yet."""
        for option, token in outcomes:
            points, ok = {}, True
            for start in range(span[0], span[1], PRICE_SPAN_DAYS * DAY):
                end = min(start + PRICE_SPAN_DAYS * DAY, span[1])
                r, status = get(session, PRICES, throttle, params={"tokenId": token, "start": start, "end": end,
                                                                   "bucketSeconds": DAY})
                if r is None:
                    ok = status != "error"
                    break
                for p in (r.json().get("data") or []):
                    d = datetime.fromtimestamp(p["timestamp"], timezone.utc).date().isoformat()
                    points[d] = p["price"]
            if not ok:
                counts["failed"] += 1
                continue
            append_jsonl(OUT / "prices.jsonl", {"question_id": qid, "option": option, "token_id": token,
                                                "prices": sorted(points.items())})
            counts["fetched" if points else "fetched_empty"] += 1

    todo = []
    for qid in question_ids:
        market = fetched.get(qid)
        span = _span(market) if market else None
        if span is None:
            counts["no_market_or_dates"] += 1
            continue
        outcomes = [(o, t) for o, t in outcome_tokens(market) if (qid, t) not in have]
        counts["already_done"] += len(outcome_tokens(market)) - len(outcomes)
        if outcomes:
            todo.append((qid, outcomes, span))
    _run(todo, lambda item: one(*item), counts, "Polymarket prices", "question")
    return dict(counts)


def apply(cases: list[Case]) -> int:
    """Fill the cases whose market was fetched; returns how many."""
    fetched, n = markets(), 0
    price_of = prices()
    for case in cases:
        market = fetched.get(case.meta["qid"])
        if not market:
            continue
        n += 1
        options = decode_json(market.get("outcomes"))
        if not case.options and isinstance(options, list):
            case.options = [str(o) for o in options]
        case.question = case.question or (market.get("question") or "").strip()
        case.resolution_criteria = case.resolution_criteria or (market.get("description") or "").strip()
        case.meta["hydrated_from"] = "polymarket"
        case.meta["market"] = {"slug": market.get("slug"), "start": day(market.get("startDate")),
                               "end": day(market.get("endDate")), "closed": day(market.get("closedTime")),
                               "clob_token_ids": decode_json(market.get("clobTokenIds"))}
        if price_of.get(case.meta["qid"]):
            case.meta["market"]["prices"] = price_of[case.meta["qid"]]
    return n
