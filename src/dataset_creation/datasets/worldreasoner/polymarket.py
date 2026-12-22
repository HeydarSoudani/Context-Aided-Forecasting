"""The wording and the daily prices of WorldReasoner's 88 Polymarket questions, which the release withholds.

Their ids carry the Polymarket market (condition) id (72 single markets) or event id (16
multi-outcome events). ``fetch`` gets the wording from Polymarket's public Gamma API into
data_raw/worldreasoner/recovered/markets.jsonl; ``fetch_prices`` the daily price of every outcome
over the market's life from its data API into prices.jsonl (one row per outcome token). ``apply``
fills the question, the criteria (the market's description) and the options (its outcomes) of the
cases, marks them ``meta.hydrated_from = "polymarket"``, and puts the prices in
``meta.market.prices``: {option: [[day, price], ...]}. A price is the market's probability of the
option that day; stage reference takes it as y_hat (kind market). The answer becomes the market's
own resolution where the prices show one (``resolution``), over the release's label.

An outcome's token: a single market has one per outcome, in the order of its outcomes; an event is a
group of yes/no markets, one per outcome, and the outcome's price is that of its market's "yes".
"""

import json
from collections import defaultdict
from datetime import date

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


def _date_key(option: str, start: str | None):
    """An option "February 28" as a date (the year from the market's start; past it, the next year), else None."""
    from datetime import datetime
    year = int(start[:4]) if start else 2000
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%B %d", "%b %d"):
        try:
            d = datetime.strptime(option.strip(), fmt).date()
        except ValueError:
            continue
        if "%Y" not in fmt:
            d = d.replace(year=year)
            if start and d.isoformat() < start:
                d = d.replace(year=year + 1)
        return d.isoformat()
    return None


def _number_key(option: str):
    """An option "75%" / "$100" / "1.5" as a number, else None (one number in the text, nothing else but units)."""
    import re
    found = re.fullmatch(r"\s*[<>≥≤]?\s*[$€£]?\s*([-+]?\d+(?:\.\d+)?)\s*(%|[kKmMbB])?\s*\+?\s*", option)
    return float(found.group(1)) if found else None


def ladder(options: list[str], start: str | None) -> tuple[list[str], bool] | None:
    """The options in order when all are dates or all are numbers, no two equal: (ordered, are dates)."""
    dates = {o: _date_key(o, start) for o in options}
    numbers = {o: _number_key(o) for o in options}
    key = dates if all(dates.values()) else numbers if all(v is not None for v in numbers.values()) else None
    if key is None or len(set(key.values())) < len(options):
        return None
    return sorted(options, key=lambda o: key[o]), key is dates


def resolution(prices: dict[str, list], options: list[str], start: str | None) -> tuple[str | None, str]:
    """What the market resolved to: (answer or None, how).

    An option won when its last price is above 0.5 (it settles at 1, a loser at 0). One winner:
    that option ("single"). Several winners: a cumulative ladder, where the options are ordered
    (dates, or numbers) and the winners are all the options from one point on: "by <date>" options
    win from the event's date on, so the answer is the earliest winner ("ladder_earliest"); "how
    high" thresholds win up to the value reached, so it is the highest winner ("ladder_highest");
    a ladder of thresholds won from one point up gives the lowest ("ladder_lowest"). Several
    winners that are not a ladder ("what will pass?"): all of them, as a JSON list in the order of
    the options (``several_answers``; answer type "multi"). Otherwise None, with why: no prices, an
    option without prices (the winners are then not all known), no winner, or every option won
    (where a ladder starts is unknown).
    """
    if not prices:
        return None, "no_prices"
    last = {o: s[-1][1] for o, s in prices.items() if s}
    winners = [o for o, p in last.items() if p is not None and float(p) > 0.5]
    if not winners:
        return None, "no_winner"
    if len(winners) == 1:
        return winners[0], "single"
    if any(o not in last for o in options):
        return None, "option_without_prices"
    if len(winners) == len(options):
        return None, "every_option_won"
    several = json.dumps([o for o in options if o in winners], ensure_ascii=False)
    steps = ladder(options, start)
    if steps is None:
        return several, "several_answers"
    ordered, are_dates = steps
    won = [o in winners for o in ordered]
    k = won.index(True)
    if all(won[k:]) and not any(won[:k]):   # winners from one point on
        if are_dates:
            return ordered[k], "ladder_earliest"
        return ordered[k], "ladder_lowest"
    j = len(won) - won[::-1].index(True)
    if all(won[:j]) and not any(won[j:]) and not are_dates:   # winners up to one point
        return ordered[j - 1], "ladder_highest"
    return several, "several_answers"


def settled(series: list) -> str | None:
    """The last day before an option's price settled: the day before the first day from which it stays
    at or above 0.95 (a winner's price settles at 1 once the outcome is known). None if it never does."""
    from datetime import date, timedelta
    points = [(d, float(p)) for d, p in series if p is not None]
    for i, (d, _) in enumerate(points):
        if all(p >= 0.95 for _, p in points[i:]):
            return (date.fromisoformat(d) - timedelta(days=1)).isoformat()
    return None


def apply(cases: list[Case]) -> int:
    """Fill the cases whose market was fetched; returns how many.

    The answer is the market's resolution (``resolution``) when there is one: Polymarket's own
    outcome is the ground truth, over the release's label. A changed answer keeps the release's in
    ``meta.answer_release`` and lists "answer" in ``case.derived``; ``meta.market.resolved`` says what
    the market resolved to and how. T1 likewise becomes the market's when y's price settled more
    than a day after the release's T1 (``settled``; the release's in ``meta.t1_release``, "t1" in
    ``case.derived``)."""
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
        answer, how = resolution(case.meta["market"].get("prices") or {}, case.options, case.meta["market"]["start"])
        case.meta["market"]["resolved"] = {"answer": answer, "how": how}
        if answer is not None and answer != case.answer:
            case.meta.setdefault("answer_release", case.answer)
            case.answer = answer
            if how == "several_answers":
                case.meta.setdefault("answer_type_release", case.answer_type)
                case.answer_type = "multi"
            if "answer" not in case.derived:
                case.derived.append("answer")
        # T1: the market's, where y's price settled more than a day after the release's T1 (the
        # outcome was not known yet on it); a T1 earlier than the release's is left alone
        known = settled((case.meta["market"].get("prices") or {}).get(case.answer) or [])
        case.meta["market"]["y_settled_after"] = known
        if known and case.t1 and (date.fromisoformat(known) - date.fromisoformat(case.t1)).days > 1:
            case.meta.setdefault("t1_release", case.t1)
            case.t1 = known
            if "t1" not in case.derived:
                case.derived.append("t1")
    return n
