"""The wording of WorldReasoner's 88 Polymarket questions, which the release withholds.

Their ids carry the Polymarket market (condition) id (72 single markets) or event id (16
multi-outcome events). ``fetch`` gets the wording from Polymarket's public Gamma API into
data_raw/worldreasoner/recovered/markets.jsonl; ``apply`` fills the question, the criteria (the
market's description) and the options (its outcomes) of the cases, and marks them
``meta.hydrated_from = "polymarket"``.
"""

from collections import defaultdict

from dataset_creation.datasets.common import day, decode_json
from dataset_creation.datasets.worldreasoner import OUT
from dataset_creation.recovery.web import USER_AGENT, Throttle, fetch as get
from dataset_creation.schema import Case
from utils.io import append_jsonl, iter_jsonl

GAMMA = "https://gamma-api.polymarket.com/markets"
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

    for qid in question_ids:
        cid, eid = market_id(qid), event_id(qid)
        if cid is None and eid is None:
            counts["not_a_polymarket_id"] += 1
            continue
        if qid in have:
            counts["already_done"] += 1
            continue
        if eid is not None:
            event, answered = ask(f"{EVENTS}/{eid}")
            if not isinstance(event, dict) or not event.get("title"):
                counts["not_found" if answered else "failed"] += 1
                continue
            append_jsonl(OUT / "markets.jsonl", {"question_id": qid, "kind": "event", **_event_row(event)})
            counts["fetched"] += 1
            continue
        rows, answered = ask(GAMMA, condition_ids=cid, closed="true")
        if not rows and answered:  # a market still open is not returned with closed=true
            rows, answered = ask(GAMMA, condition_ids=cid)
        market = next((m for m in rows or [] if (m.get("conditionId") or "").lower() == cid.lower()), None)
        if market is None:
            counts["not_found" if answered else "failed"] += 1
            continue
        append_jsonl(OUT / "markets.jsonl", {"question_id": qid, **{k: market.get(k) for k in MARKET_FIELDS}})
        counts["fetched"] += 1
    return dict(counts)


def apply(cases: list[Case]) -> int:
    """Fill the cases whose market was fetched; returns how many."""
    fetched, n = markets(), 0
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
    return n
