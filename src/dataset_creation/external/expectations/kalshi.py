"""Kalshi's monthly markets on US data (public API, no key): what traders expected a figure to be.

One event per series and month, a ladder of markets "above <strike>". ``fetch`` saves the settled
markets of the ``SERIES`` (markets.jsonl) and the daily quotes of the events asked for (quotes.jsonl)
in data_raw/expectations/kalshi/. The price of a day is the middle of the closing bid and ask; where
they are more than ``MAX_SPREAD`` apart (an empty book), the last trade; without one, none.
"""

import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache

from dataset_creation.external.expectations import ROOT
from utils import console
from utils.io import append_jsonl, iter_appended, iter_jsonl, write_jsonl
from utils.web import USER_AGENT, Throttle, fetch as get

API = "https://api.elections.kalshi.com/trade-api/v2"
OUT = ROOT / "kalshi"
SERIES = {"cpi": "KXCPI", "core_cpi": "KXCPICORE", "payrolls": "KXPAYROLLS", "unemployment": "KXU3",
          "fed_funds": "KXFED", "gasoline": "KXAAAGASM"}
KEEP = ("ticker", "event_ticker", "title", "floor_strike", "expiration_value", "result", "open_time", "close_time",
        "rules_primary")
MAX_SPREAD = 0.2
_MONTH = re.compile(r"-(\d\d)([A-Z]{3})(\d\d)?([A-Z])?(?:-|$)")
_MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()


def _number(text) -> float | None:
    m = re.search(r"-?\d[\d,]*\.?\d*", str(text or ""))
    return float(m.group(0).replace(",", "")) if m else None


def strike(market: dict) -> float | None:
    if market.get("floor_strike") is not None:
        return float(market["floor_strike"])
    m = re.search(r"-T(-?[\d.]+)$", market["ticker"])
    return float(m.group(1)) if m else None


def _rank(event: dict) -> tuple:
    """Of two events on one month, the higher is used: the one settled on a published figure, then the one
    that closed last (the other was closed early and replaced), then the plain ticker."""
    return event["value"] is not None, event["close"], -len(event["event"])


@lru_cache(maxsize=1)
def events() -> dict[tuple[str, str], dict]:
    """(series name, "YYYY-MM") -> {event, markets, close, value}: ``close`` the day the figure came
    out, ``value`` the figure as published."""
    path, groups = OUT / "markets.jsonl", defaultdict(list)
    for m in iter_jsonl(path) if path.is_file() else ():
        groups[(m["series"], m["event_ticker"])].append(m)
    out: dict[tuple[str, str], dict] = {}
    for (series, ticker), ms in groups.items():
        found = _MONTH.search(ticker)
        if not found or found.group(2) not in _MONTHS:
            continue
        month = f"20{found.group(1)}-{_MONTHS.index(found.group(2)) + 1:02d}"
        value = next((v for m in ms if (v := _number(m.get("expiration_value"))) is not None), None)
        if value is None and series == "fed_funds":   # not always filled in: the lowest bound it was not above
            value = min((k for m in ms if m.get("result") == "no" and (k := strike(m)) is not None), default=None)
        event = {"event": ticker, "markets": ms, "close": max(m["close_time"] for m in ms)[:10], "value": value}
        have = out.get((series, month))
        if have is None or _rank(event) > _rank(have):
            out[(series, month)] = event
    return out


@lru_cache(maxsize=1)
def _quotes() -> dict[str, list]:
    path = OUT / "quotes.jsonl"
    return {r["ticker"]: r["prices"] for r in iter_appended(path)} if path.is_file() else {}


def ladder_days(event: dict, last: str) -> list[tuple[str, dict[float, float]]]:
    """[(day, {strike: P(above)})] up to ``last``; a strike without a price that day keeps its last one."""
    series = {strike(m): dict(_quotes().get(m["ticker"]) or []) for m in event["markets"] if strike(m) is not None}
    now: dict[float, float] = {}
    out = []
    for d in sorted({d for s in series.values() for d in s if d <= last}):
        now.update({k: s[d] for k, s in series.items() if d in s})
        out.append((d, dict(now)))
    return out


def _price(c: dict) -> float | None:
    def close(side):
        v = (c.get(side) or {}).get("close")
        return None if v is None else float(v)
    bid, ask, trade = close("yes_bid"), close("yes_ask"), close("price")
    if bid is not None and ask is not None and ask - bid <= MAX_SPREAD:
        return round((bid + ask) / 2, 4)
    if trade is None:
        previous = (c.get("price") or {}).get("previous")
        trade = None if previous is None else float(previous)
    return trade


def fetch(needed: set[tuple[str, str]], say) -> dict:
    """The settled markets of every series, fetched once (delete markets.jsonl to fetch them again, for months settled since),
    and the quotes of the needed (series, month) pairs."""
    import requests

    session, throttle, counts = requests.Session(), Throttle(0.35), defaultdict(int)
    session.headers["User-Agent"] = USER_AGENT
    if not (OUT / "markets.jsonl").is_file():
        rows = []
        for name, series in SERIES.items():
            cursor = None
            while True:
                r, status = get(session, f"{API}/historical/markets", throttle,
                                params={"series_ticker": series, "limit": 1000, **({"cursor": cursor} if cursor else {})})
                if r is None:
                    say(f"kalshi: {series} not read ({status}); run again")
                    counts["failed"] += 1
                    break
                page = r.json()
                rows += [{"series": name, **{k: m.get(k) for k in KEEP}} for m in page.get("markets") or []]
                cursor = page.get("cursor")
                if not cursor:
                    break
        if counts["failed"]:
            return dict(counts)
        write_jsonl(OUT / "markets.jsonl", rows)
        events.cache_clear()
    have, todo = set(_quotes()), []
    for key in sorted(needed):
        event = events().get(key)
        if event is None:
            counts["no_event"] += 1
            continue
        new = [m for m in event["markets"] if m["ticker"] not in have]
        if len(new) < len(event["markets"]):
            counts["already_done"] += len(event["markets"]) - len(new)
        todo += new
    with console.step_bar(len(todo), "kalshi: daily quotes", unit="market") as bar:
        for m in todo:
            start, end = (int(datetime.fromisoformat(m[k].replace("Z", "+00:00")).timestamp()) for k in ("open_time", "close_time"))
            r, status = get(session, f"{API}/historical/markets/{m['ticker']}/candlesticks", throttle,
                            params={"start_ts": start - 86400, "end_ts": end + 86400, "period_interval": 1440})
            bar.update(1)
            if r is None:
                counts["failed" if status == "error" else "no_quotes"] += 1
                continue
            points = [(datetime.fromtimestamp(c["end_period_ts"] - 1, timezone.utc).date().isoformat(), _price(c))
                      for c in r.json().get("candlesticks") or []]
            append_jsonl(OUT / "quotes.jsonl", {"ticker": m["ticker"], "fetched": time.strftime("%Y-%m-%d"),
                                                "prices": [p for p in points if p[1] is not None]})
            counts["fetched"] += 1
    _quotes.cache_clear()
    return dict(counts)
