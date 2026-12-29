"""Stage questions, step complete, for Forecast-Dojo: the daily prices of its events, from Polymarket's public API.

The release has the prices of three or more dates. The event it names (``event_id``) is read again with the price of every
outcome on every day it was open (external/expectations/polymarket.py), into data_raw/forecast_dojo/daily_prices.jsonl.
Resumable: an event that is there is not asked again; one the API did not give is asked by the next run.

``apply`` puts them in the place of the release's when they are of the same question: exactly one outcome won and it is the
release's answer, and every option of the release is an outcome of the event. The case is then ``meta.market.daily``, and
its options are the outcomes with a price. Else it keeps the prices of the release, and ``meta.market.why`` says why.
"""

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from dataset_creation.datasets.forecast_dojo import RAW
from dataset_creation.external.expectations.polymarket import GAMMA, Client, event_prices, slim
from dataset_creation.schema import Case, Doc
from utils import console
from utils.io import append_jsonl, iter_appended

DEFAULTS = {"enabled": True}
WAYBACK = False   # nothing is asked of the Wayback Machine
WORKERS = 6       # events at once
FILE = RAW / "daily_prices.jsonl"


def fetched() -> dict[str, dict]:
    """event id -> {"event": what is kept of it (``slim``; None: Polymarket has no such event), "prices"}."""
    return {r["id"]: r for r in iter_appended(FILE)} if FILE.is_file() else {}


def read_event(client: Client, event_id: str) -> dict | None:
    """The row of an event; None when the API did not answer."""
    found, status = client.ask(f"{GAMMA}/events/{event_id}")
    if status == "error":
        return None
    event = slim(found) if found else None
    prices = {}
    if event and event["start"] and event["closed"] and event["outcomes"]:
        prices = event_prices(client, event)
        if prices is None:
            return None
    return {"id": event_id, "event": event, "prices": prices, "fetched": time.strftime("%Y-%m-%d")}


def fetch(cases: list[Case], docs: list[Doc], opts: dict, budget, online) -> dict:
    have = fetched()
    todo = [c.meta["qid"] for c in cases if c.meta["qid"] not in have]
    client, done, failed = Client(0.08, timeout=40), 0, 0   # one pace for all threads
    bar = console.step_bar(len(todo), "forecast_dojo: daily prices", unit="event")
    with ThreadPoolExecutor(WORKERS) as pool:
        for row in pool.map(lambda i: None if budget.over() else read_event(client, i), todo):
            if row is None:
                failed += not budget.over()
            else:
                append_jsonl(FILE, row)
                done += 1
            bar.note = f"{done} read" + (f", {failed} not answered" if failed else "")
            bar.update()
    bar.close()
    return {"events_fetched": done, "events_not_answered": failed, "finished": done == len(todo)}


def why_not(case: Case, row: dict | None) -> str | None:
    """Why the daily prices of an event cannot be used for the case; None: they can."""
    if row is None:
        return "not_fetched"
    if not row["event"] or not row["prices"]:
        return "not_on_polymarket" if not row["event"] else "no_prices"
    outcomes = row["event"]["outcomes"]
    if [o["label"] for o in outcomes if o["won"]] != [case.answer]:
        return "another_outcome"
    if not set(case.options) <= {o["label"] for o in outcomes}:
        return "other_options"
    return None if case.answer in row["prices"] else "no_price_of_the_outcome"


def apply(cases: list[Case], docs: list[Doc]) -> None:
    have = fetched()
    for case in cases:
        market, row = case.meta["market"], have.get(case.meta["qid"])
        why = why_not(case, row)
        if why:
            market.update(daily=False, why=why)
            continue
        market.update(daily=True, prices=row["prices"], one_market=row["event"]["one_market"])
        case.options += [o for o in row["prices"] if o not in case.options]   # the release lists the main ones only


def report(cases: list[Case], docs: list[Doc], opts: dict) -> dict:
    markets = [c.meta["market"] for c in cases]
    return {"events": len(cases), "with_daily_prices": sum(bool(m.get("daily")) for m in markets),
            "without": dict(Counter(m.get("why") or "not_fetched" for m in markets if not m.get("daily")).most_common())}


def summary(metrics: dict) -> str:
    return (f"daily prices of {metrics['with_daily_prices']:,}/{metrics['events']:,} events"
            + (" (" + ", ".join(f"{n} {why}" for why, n in metrics["without"].items()) + ")" if metrics["without"] else ""))
