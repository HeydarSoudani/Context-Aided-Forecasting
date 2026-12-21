"""Stage reference for WorldReasoner: the 88 Polymarket questions take y_hat and T0 from the data (``decide``).

No LLM reads anything for them. The market says what traders expected each day: y_hat and T0 come
from it. The release's gold timeline (``intermediate.events``: dated events, the key ones ranked,
with their documents) is reported against the chosen T0, for stage causes and for checking.

  1. timeline   each day of the market, up to T1 - min_gap_days: the favourite outcome (the highest
                price; prices carried forward on days an outcome has none) and its price. A day with
                two outcomes at the top price has no favourite.
  2. checks     on the market's last day (its resolution): outcome prices summing to more than
                ``NOT_EXCLUSIVE_SUM`` mean several options won, so "the favourite" means nothing
                (``options_not_exclusive``: cumulative "by <date>" options, "what will pass?"); a
                favourite other than y means the release's answer and the market's resolution
                disagree (``answer_disagrees_with_market``: a label to check, not a miss).
  3. wrong days the days the favourite is not y. None: the market was right all along, there is no
                miss to explain (``market_right_throughout``; the case stays in Task 1).
  4. T0         the wrong day the market was most confident against y (y's price lowest; the latest
                of equal ones). Chosen per case, with no threshold. The gold key events are not used
                to place T0: in the smoke test they were often the outcome itself (the fight, the
                vote), not what moved the market; they are reported instead.
  5. y_hat      the favourite on T0, its price the probability (kind market, held by Polymarket
                traders, doc_id polymarket/<slug>).

Reported with the choice, not used to filter: the days and stretches the market was wrong, how many
market days before T0 (a T0 in the first days of a thin market is worth a look), the key
events before and after T0 and their documents, the rise of y's price within ``jump_days`` of each
key event after T0, the price of y_hat (a weak favourite is for stage filter to judge), the documents
before and after T0 (``choose.counts``), and the whole timeline.

This is the one place before step deviation that sees y: it picks, among real published
expectations (the market's favourite each day), a day the market was wrong. The favourite is by
definition the prevailing view, so no minority view can be picked. WorldReasoner's own question date
(``question_start``) does not bound T0: it is the release's evaluation setting, not ours.
"""

from datetime import date

from dataset_creation.schema import Case
from dataset_creation.stages.reference import choose
from dataset_creation.stages.reference.hooks import shift

NOT_EXCLUSIVE_SUM = 1.5   # outcome prices summing to more at close: several options won (not one answer)
JUMP_DAYS = 2   # the rise of y's price is measured from the day before a key event to this many days after it


def timeline(prices: dict[str, list], last: str) -> list[tuple[str, str | None, float, dict[str, float]]]:
    """[(day, favourite or None on a tie, its price, every outcome's price)] up to ``last``."""
    series = {o: dict((d, float(p)) for d, p in s) for o, s in prices.items()}
    days = sorted({d for s in series.values() for d in s if d <= last})
    now: dict[str, float] = {}
    out = []
    for d in days:
        for o, s in series.items():
            if d in s:
                now[o] = s[d]
        if not now:
            continue
        top = max(now.values())
        leaders = [o for o, p in now.items() if p == top]
        out.append((d, leaders[0] if len(leaders) == 1 else None, top, dict(now)))
    return out


def _stretches(days: list[str], wrong: set[str]) -> list[tuple[str, str]]:
    """The runs of consecutive timeline days that are wrong: [(first, last)]."""
    runs, start, prev = [], None, None
    for d in days:
        if d in wrong:
            start = start or d
            prev = d
        elif start:
            runs.append((start, prev))
            start = None
    if start:
        runs.append((start, prev))
    return runs


def _price_of(tl, option: str, day: str) -> float | None:
    """The price of ``option`` on the last timeline day up to ``day``."""
    p = None
    for d, _, _, ps in tl:
        if d > day:
            break
        p = ps.get(option, p)
    return p


def decide(case: Case, cfg: dict, dates: list[str]) -> dict | None:
    """None for a case without a market (the LLM path takes it); else {"reason"} (excluded) or
    {"best", "info"}: y_hat as an expectation (value, normalized, kind, ..., t0) and what happened."""
    m = case.meta.get("market")
    if case.meta.get("origin") != "polymarket" or m is None:
        return None
    prices = m.get("prices") or {}
    if not prices:
        return {"reason": "no_market_prices", "info": {"market": m.get("slug")}}
    y = choose.normalize(case.answer, case.answer_type, case.options)
    if y is None or not case.t1:
        return {"reason": "answer_not_comparable", "info": {"answer": case.answer[:100]}}
    close = timeline(prices, "9999-12-31")[-1]   # the market's last day: it shows how it resolved
    info: dict = {"market": m.get("slug"), "close": {"favourite": close[1], "price_sum": round(sum(close[3].values()), 3)}}
    if sum(close[3].values()) > NOT_EXCLUSIVE_SUM:
        return {"reason": "options_not_exclusive", "info": info}
    if close[1] is not None and close[1] != y:
        return {"reason": "answer_disagrees_with_market", "info": info}
    tl = timeline(prices, shift(case.t1, -int(cfg["min_gap_days"])))
    days = [d for d, *_ in tl]
    fav = {d: f for d, f, _, _ in tl}
    wrong = {d for d in days if fav[d] is not None and fav[d] != y}
    runs = _stretches(days, wrong)
    info.update(market_days=len(tl), wrong_days=len(wrong), wrong_stretches=len(runs),
                no_favourite_days=sum(f is None for f in fav.values()))
    info["timeline"] = [[d, f, round(p, 3)] for d, f, p, _ in tl]
    if not wrong:
        return {"reason": "market_right_throughout", "info": info}

    # T0: the day the market was most confident against y (y's price lowest; the latest such day)
    y_price = {d: ps.get(y, 0.0) for d, _, _, ps in tl}
    t0 = min(wrong, key=lambda d: (y_price[d], tuple(-ord(ch) for ch in d)))
    run = next(r for r in runs if r[0] <= t0 <= r[1])
    after_run = [d for d in days if d > run[1]]
    crossover = after_run[0] if after_run else case.t1
    events = [{**e, "occurred": e["occurred"][:10]} for e in (case.intermediate or {}).get("events") or []
              if e.get("is_key_event") and day_ok(e.get("occurred")) and e["occurred"][:10] <= case.t1]

    _, f0, p0, ps0 = next(x for x in tl if x[0] == t0)
    post = [e for e in events if e["occurred"] > t0]
    pre = [e for e in events if e["occurred"] <= t0]
    rises = []
    for e in post:
        before = _price_of(tl, y, shift(e["occurred"], -1))
        after = _price_of(tl, y, shift(e["occurred"], JUMP_DAYS))
        if before is not None and after is not None:
            rises.append(round(after - before, 3))
    n_pre, n_post = choose.counts(dates, t0, case.t1, cfg)
    info.update(t0=t0, crossover=crossover, days_from_market_start=days.index(t0), y_hat_price=round(p0, 3),
                y_price_at_t0=round(ps0.get(y, 0.0), 3),
                stretch_days=(date.fromisoformat(run[1]) - date.fromisoformat(run[0])).days + 1,
                key_events_pre=len(pre), key_events_post=len(post),
                key_event_docs_pre=sum(len(e.get("doc_ids") or []) for e in pre),
                key_event_docs_post=sum(len(e.get("doc_ids") or []) for e in post),
                y_price_rise_near_key_events=rises, pre=n_pre, post=n_post)
    top = sorted(ps0.items(), key=lambda kv: -kv[1])
    best = {"value": f0, "normalized": f0, "kind": "market", "holder": "Polymarket traders",
            "quote": f"Polymarket ({m.get('slug')}), {t0}: " + ", ".join(f"{o} {q:.3f}" for o, q in top[:4]),
            "probability": round(p0, 4), "strength": "clear", "date": t0, "source": "market",
            "doc_id": f"polymarket/{m.get('slug')}", "verdict": "ok", "t0": t0}
    return {"best": best, "info": info}


def day_ok(d) -> bool:
    return isinstance(d, str) and len(d) >= 10 and d[:4].isdigit()
