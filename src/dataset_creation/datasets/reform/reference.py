"""Stage reference for ReFoRM: y_hat from published expectations of the same figure.

The release has no consensus value, but its questions come from fixed families (``finance.family_id``),
each about a figure somebody publishes expectations of:

    CPI, core CPI, payrolls, unemployment,       the traders of Kalshi's monthly markets (daily prices);
    Fed funds, gasoline                          CPI and core CPI without a market: the nowcast;
                                                 gasoline without one: the EIA
    PCE prices                                   the Cleveland Fed's daily nowcast
    WTI, Brent, natural gas, diesel              the EIA's Short-Term Energy Outlook of the target month
    revenue of Nvidia, Meta, Amazon              the company's own guidance, quoted from documents (guidance.py)

The others (yields, indices, spreads, volatility, other macro series, the other companies) are open.

For the open cases the judge (stages/reference/judge.py, prompts/judge/reform.txt) is asked for the
figure itself, which the annotations name (``judge_question``: the entity and the period of
``meta.finance``), by kind of family (``JUDGED``):
    revenue   the revenue expected for the company's quarter (consensus or guidance), in dollars
    change    the expected change on the month before, in percent (CPI, PCE, retail sales, ...)
    jobs      the jobs payrolls were expected to add
    figure    the expected level of a published figure (unemployment rate, housing starts, ...)
    price     the level a price, yield, index or spread was expected to end the month at
Fed funds has no kind: its monthly average follows from meeting decisions, not from a figure somebody
states. ``judge_value`` puts what the judge copied (a number as the passage writes it) in the question's
options, with the same arithmetic as the rules; a number it cannot read, or a level in another unit
than the series (not within a factor two of the value of the period before, whatever the thousands), is
not used.

The questions ask for the change from the previous period, as a range or as "at least x". What is
expected is a level or a change, so it is put in the question's options with the release's own numbers:
the previous value is the resolved value less its change (``intermediate.resolution``).
  Kalshi     P(at least x) from the ladder of "above <strike>" markets (external/expectations/survival.py) gives
             each option's probability; the day's expectation is the most probable one. Fed funds: the
             monthly average follows from the rate before the meeting, the day of the meeting, and the
             probability of each new rate. Gasoline: Kalshi's figure is AAA's price on the last day of the
             month, so its change is taken from the month before in the same series; when that gives another
             option than y (the question is about the EIA's price), the EIA's forecast is used.
  EIA        a monthly average, where the question compares ends of months: the end of the month is taken
             as the mean of the forecasts of that month and the next (``conversion``: approximate). It is
             tried on the averages as they turned out (the issue two months on): when that does not give
             y, the case is impossible (``conversion_does_not_give_y``); without that issue it is used
             unchecked (``conversion_checked``: false). ``margin``: how far, in points, the expected
             change is from the nearest border between two options.
  guidance   only when it is not older than T0 may be (``days_before``), else the case is open;
             the middle of the company's range; which options its ends fall in is recorded.
``answer_disagrees_with_market``: the figure as first published gives another option than y (payrolls are
revised for years): the case is about a revision, not a miss.

T1 is when the release considers the figure available, up to weeks after it was published. ``known`` is the
day it came out:
  revenue                     the day of the results (src/dataset_creation/annotations/reference/earnings_dates/reform.yaml)
  prices, yields and other    the end of the month: the series is there to see every day or week (``WATCHED``)
  daily or weekly series
  a statistic of the month    the market's last day, or the first day the nowcast shows it; without them the
                              earliest day it usually comes out (``USUAL``): some days too early at times,
                              never knowingly too late
No figure can be reported before its period ends (``earliest_outcome``).
"""

import calendar
import re
from datetime import date
from functools import lru_cache

import yaml

from dataset_creation.datasets.reform import guidance
from dataset_creation.external.expectations import kalshi, official
from dataset_creation.external.expectations.survival import Survival
from dataset_creation.schema import Case
from dataset_creation.stages.reference import values
from dataset_creation.stages.reference.contract import Expectation, Found, found, impossible, still_open
from dataset_creation.stages.reference.markets import from_prices
from utils.normalize import shift
from utils.paths import CHECKED_ROOT

KALSHI = {"us_cpi_monthly_change": "cpi", "us_core_cpi_monthly_change": "core_cpi", "us_payroll_monthly_growth": "payrolls",
          "us_unemployment_rate_change": "unemployment", "fed_funds_monthly_change": "fed_funds",
          "us_gasoline_monthly_change": "gasoline"}
NOWCAST = {"us_cpi_monthly_change": "cpi", "us_core_cpi_monthly_change": "core_cpi", "us_pce_price_monthly_change": "pce"}
STEO = {"wti_monthly_return": "wti", "brent_monthly_return": "brent", "henry_hub_monthly_return": "henry_hub",
        "us_diesel_monthly_change": "diesel", "us_gasoline_monthly_change": "gasoline"}
GUIDANCE = {"nvda": "NVDA", "meta": "META", "amzn": "AMZN"}
ROUNDED = {"cpi": 0.1, "core_cpi": 0.1, "unemployment": 0.1}   # how the figure is published


def _family(case: Case) -> str:
    return case.meta["finance"]["family_id"]


def _month(case: Case) -> str:
    return case.meta["finance"]["target_period"][-10:][:7]


def _before(month: str) -> str:
    y, m = int(month[:4]), int(month[5:7])
    return f"{y - (m == 1)}-{(m - 2) % 12 + 1:02d}"


def expectations_needed(case: Case) -> dict[str, set]:
    """What to fetch for the case (external/expectations/fetch.py)."""
    family, month, out = _family(case), _month(case) if case.meta["finance"]["category"] != "corporate_earnings" else "", {}
    if family in KALSHI:
        out["kalshi"] = {(KALSHI[family], month)}
    if family in STEO:   # the issue of the month, and the one two months on: it has the averages as they turned out
        out["steo"] = {month, official.next_month(official.next_month(month))}
    return out


# ── the question's options ───────────────────────────────────────────────────

def _option(case: Case, change: float) -> str:
    """The option a change falls in."""
    t = case.intermediate["thresholds"]
    if isinstance(t, dict):
        return case.options[0 if change < t["lower"] - 1e-9 else 1 if change < t["upper"] - 1e-9 else 2]
    return case.options[0 if change >= t - 1e-9 else 1]


def _y(case: Case) -> str:
    """y as its option is written (the release answers "No" to the options "yes", "no")."""
    return next(o for o in case.options if o.lower() == case.answer.lower())


def _shares(case: Case, at_least) -> dict[str, float] | None:
    """{option: probability} from ``at_least(change)`` -> P(the change is at least that), None: unknown."""
    t = case.intermediate["thresholds"]
    if isinstance(t, dict):
        low, high = at_least(t["lower"]), at_least(t["upper"])
        return None if low is None or high is None else dict(zip(case.options, (1 - low, low - high, high)))
    p = at_least(t)
    return None if p is None else dict(zip(case.options, (p, 1 - p)))


def _previous(case: Case) -> float:
    """The value of the period before."""
    r = case.intermediate["resolution"]
    if "mode 'pct'" in case.resolution_criteria:
        return r["resolution_value"] / (1 + r["target_change"] / 100)
    return r["resolution_value"] - r["target_change"]


# ── the sources ──────────────────────────────────────────────────────────────

def _ladder_text(ladder: dict[float, float]) -> dict[str, float]:
    near = sorted(ladder, key=lambda k: abs(ladder[k] - 0.5))[:4]
    return {f"above {k:g}": ladder[k] for k in sorted(near)}


def _kalshi_market(case: Case, series: str, event: dict):
    """(at_least(ladder) -> function of a change, the change the published figure means, first usable day)."""
    earlier = kalshi.events().get((series, _before(_month(case))))
    step = ROUNDED.get(series, 0.0)
    if series in ("cpi", "core_cpi"):
        value = lambda change: change                                              # noqa: E731
        back = lambda x: x                                                         # noqa: E731
    elif series == "payrolls":   # jobs added, of a level in thousands
        level = _previous(case) * 1000
        value = lambda change: change / 100 * level                                # noqa: E731
        back = lambda x: x / level * 100                                           # noqa: E731
    elif series == "unemployment":
        level = _previous(case)
        value = lambda change: level + change                                      # noqa: E731
        back = lambda x: x - level                                                 # noqa: E731
    else:                        # gasoline: AAA's price against AAA's a month before
        if earlier is None or not earlier["value"]:
            return None
        level = earlier["value"]
        value = lambda change: level * (1 + change / 100)                          # noqa: E731
        back = lambda x: (x / level - 1) * 100                                     # noqa: E731

    def chances(ladder: dict[float, float]):
        s = Survival(ladder, step, discrete=series == "unemployment")
        return lambda change: s.at_least(value(change))
    start = earlier["close"] if earlier and series in ("unemployment", "gasoline") else ""   # the value before is known
    half = step / 2 if series in ("cpi", "core_cpi") else 0.0   # published rounded: the option may be either side
    published = {_option(case, back(event["value"] + d)) for d in (-half, 0.0, half - 1e-6 if half else 0.0)} \
        if event["value"] is not None else set()
    return chances, published, start


def _meetings(month: str) -> list[dict]:
    """The Fed's meetings with a market, up to the one of ``month``, oldest first."""
    return [e for (s, m), e in sorted(kalshi.events().items()) if s == "fed_funds" and m <= month and e["value"] is not None]


def _fed_funds(case: Case, event: dict):
    """The same for the Fed funds rate: the change of the monthly average by the upper bound the meeting sets."""
    past = [e for e in _meetings(_month(case)) if e["close"] < event["close"]]
    if len(past) < 2 or event["value"] is None:
        return None
    last, before_last = past[-1], past[-2]
    average, bound = _previous(case), last["value"]
    rate = average   # the effective rate before the meeting
    if last["close"][:7] == _before(_month(case)):   # it changed during the month before: undo its average
        y, m = int(last["close"][:4]), int(last["close"][5:7])
        rate += (bound - before_last["value"]) * int(last["close"][8:10]) / calendar.monthrange(y, m)[1]
    y, m, d = (int(x) for x in event["close"].split("-"))
    length = calendar.monthrange(y, m)[1]

    def change(new_bound: float) -> float:
        return round(rate + (new_bound - bound) * (length - d) / length, 2) - average

    def chances(ladder: dict[float, float]) -> dict[str, float]:
        strikes, out, p = sorted(ladder), dict.fromkeys(case.options, 0.0), 1.0
        for k in strikes:   # the bound is k when it is above the strike below and not above k
            above = min(p, ladder[k])
            out[_option(case, round(change(k), 4))] += p - above
            p = above
        out[_option(case, round(change(strikes[-1] + 0.25), 4))] += p
        return out
    return chances, {_option(case, round(change(event["value"]), 4))}, last["close"]


def _from_kalshi(case: Case, series: str, cfg: dict) -> Found | None:
    event = kalshi.events().get((series, _month(case)))
    if event is None:
        return None
    market = _fed_funds(case, event) if series == "fed_funds" else _kalshi_market(case, series, event)
    if market is None:
        return None
    chances, published, start = market
    info = {"expectation": "kalshi", "market": event["event"], "published": event["value"]}
    if published and _y(case) not in published:
        if series == "gasoline":
            return None   # AAA's price moved otherwise than the EIA's, which y is about: use the EIA's forecast
        return impossible("answer_disagrees_with_market", **info, published_option=sorted(published))
    prices: dict[str, list] = {o: [] for o in case.options}
    ladders = {}
    for d, ladder in kalshi.ladder_days(event, shift(event["close"], -int(cfg["min_gap_days"]))):
        shares = (chances(ladder) if series == "fed_funds" else _shares(case, chances(ladder))) if len(ladder) > 1 and d > start else None
        if shares is None:
            continue
        ladders[d] = ladder
        for o, p in shares.items():
            prices[o].append([d, round(max(0.0, p), 4)])
    if not ladders:
        return None
    out = from_prices(prices, _y(case), "9999-12-31", doc_id=f"kalshi/{event['event']}", source=f"Kalshi ({event['event']})",
                      holder="Kalshi traders", **info)
    for e in out.expectations:   # the quote also gives the prices themselves
        e.quote += " (from " + ", ".join(f"{k} {p:.2f}" for k, p in _ladder_text(ladders[e.date]).items()) + ")"
    return out


def _from_nowcast(case: Case, series: str, cfg: dict) -> Found | None:
    n = official.nowcast(series, _month(case))
    if n is None:
        return None
    info = {"expectation": "cleveland_nowcast", "published": n["actual"]}
    if n["actual"] is not None:
        near = {_option(case, n["actual"] + d) for d in (-0.02, 0.0, 0.02)}   # the file's figure is rounded and may be revised
        if _y(case) not in near:
            return impossible("answer_disagrees_with_market", **info, published_option=sorted(near))
    last = shift(min(n["released"] or case.t1, case.t1), -int(cfg["min_gap_days"]))
    return found([Expectation(date=d, value=_option(case, v), source="official", kind="forecast", holder="Cleveland Fed",
                              doc_id=f"clevelandfed-nowcast/{_month(case)}",
                              quote=f"Cleveland Fed inflation nowcast, {d}: {series} of {_month(case)}, {v:.2f}% on the month before")
                  for d, v in n["days"] if d <= last], daily=True, **info) if any(d <= last for d, _ in n["days"]) else None


def _from_steo(case: Case, series: str) -> Found | None:
    month = _month(case)
    issue = official.steo(month)
    if issue is None:
        return None
    this, after = (issue["prices"].get(series, {}).get(m) for m in (month, official.next_month(month)))
    if this is None or after is None:
        return None
    end, before = (this + after) / 2, _previous(case)
    change = (end / before - 1) * 100
    name = official.issue_of(month)
    t = case.intermediate["thresholds"]
    # the conversion itself, tried on the averages as they turned out: when it does not give y, an
    # expectation put through it cannot be compared with y
    later = official.steo(official.next_month(official.next_month(month)))
    real = [((later or {}).get("prices") or {}).get(series, {}).get(m) for m in (month, official.next_month(month))]
    checked = None not in real
    if checked and _option(case, (sum(real) / 2 / before - 1) * 100) != _y(case):
        return impossible("conversion_does_not_give_y", expectation="eia_steo", realised_averages=real,
                          realised_change=round((sum(real) / 2 / before - 1) * 100, 3))
    margin = min(abs(change - b) for b in (t.values() if isinstance(t, dict) else [t]))
    return found([Expectation(date=issue["published"], value=_option(case, change), source="official", kind="forecast",
                              holder="US Energy Information Administration", doc_id=f"eia-steo/{name}",
                              quote=f"EIA Short-Term Energy Outlook of {month}, {series}: monthly average ${this:.2f} in {month}, "
                                    f"${after:.2f} in {official.next_month(month)}")],
                 expectation="eia_steo", conversion="end of month = mean of two monthly averages", conversion_checked=checked,
                 expected_level=round(end, 3), previous_level=round(before, 3), expected_change=round(change, 3),
                 margin=round(margin, 3))


def _revenue_option(case: Case, billions: float) -> str | None:
    """The option a revenue of the quarter falls in; None when the release does not give the growth."""
    r = case.intermediate["resolution"]
    m = re.search(r"growth was (-?[\d.]+) percent and growth acceleration was (-?[\d.]+)", r["reasoning"])
    if not m:
        return None
    growth, faster = float(m.group(1)), float(m.group(2))
    year_ago = r["resolution_value"] / (1 + growth / 100)
    expected = (billions * 1e9 / year_ago - 1) * 100
    # "at least the growth of the quarter before", or the change of the growth, by the question
    return _option(case, expected if not isinstance(case.intermediate["thresholds"], dict) else expected - (growth - faster))


def _from_guidance(case: Case, company: str, cfg: dict) -> Found | None:
    r = case.intermediate["resolution"]
    if _revenue_option(case, 1.0) is None:
        return None
    end = r["source_observation_date"]
    option = lambda billions: _revenue_option(case, billions)   # noqa: E731
    said = guidance.of_quarter(company, end)
    if not said:
        return None
    if max(s["date"] for s in said) < shift(known(case), -int(cfg["days_before"])):
        return None   # no day of it can be T0: the judge looks for what was expected later, the analysts' consensus
    low, high = said[0]["low"], said[0]["high"]
    return found([Expectation(date=s["date"], value=option((low + high) / 2), source="corpus", kind="guidance",
                              holder=case.meta["finance"]["entity"], doc_id=s["doc_id"], quote=s["quote"]) for s in said],
                 expectation="guidance", guidance_billions=[low, high], guidance_options=sorted({option(low), option(high)}))


def rules(case: Case, cfg: dict, docs: dict) -> Found:
    family = _family(case)
    for source, call in ((KALSHI, lambda s: _from_kalshi(case, s, cfg)), (NOWCAST, lambda s: _from_nowcast(case, s, cfg)),
                         (STEO, lambda s: _from_steo(case, s)),
                         (GUIDANCE, lambda s: _from_guidance(case, s, cfg))):
        key = family.split("_")[0] if source is GUIDANCE else family
        result = call(source[key]) if key in source else None
        if result is not None:
            return result
    return still_open()


# ── the judge ────────────────────────────────────────────────────────────────

# family -> the kind of figure the judge is asked for (prompts/judge/reform.txt)
JUDGED = {
    **{f: "change" for f in ("us_cpi_monthly_change", "us_core_cpi_monthly_change", "us_pce_price_monthly_change",
                             "us_retail_sales_monthly_growth", "us_industrial_production_monthly_growth")},
    "us_payroll_monthly_growth": "jobs",
    **{f: "figure" for f in ("us_unemployment_rate_change", "us_housing_starts_monthly_growth", "us_m2_monthly_growth",
                             "fed_balance_sheet_monthly_growth", "stl_financial_stress_monthly_change")},
    **{f: "price" for f in (
        "wti_monthly_return", "brent_monthly_return", "henry_hub_monthly_return", "us_diesel_monthly_change",
        "us_gasoline_monthly_change", "global_aluminum_monthly_return", "global_copper_monthly_return",
        "global_wheat_monthly_return", "broad_usd_monthly_return", "nasdaq_monthly_return", "sp500_monthly_return",
        "vix_monthly_change", "us_baa_credit_spread_change", "us_high_yield_spread_monthly_change",
        "us_10y_yield_monthly_change", "us_10y_real_yield_monthly_change", "us_2y_yield_monthly_change",
        "us_30y_yield_monthly_change", "us_3m_yield_monthly_change", "us_5y_breakeven_monthly_change")},
}
COMPANY = {"googl": r"alphabet|google|googl", "meta": r"meta|facebook", "nvda": r"nvidia|nvda", "aapl": r"apple|aapl",
           "amzn": r"amazon|amzn", "msft": r"microsoft|msft", "tsla": r"tesla|tsla", "wmt": r"walmart|wmt"}
_DOWN = re.compile(r"\b(?:fall|fell|drop|decline|decrease|loss|lost|shed|contract\w*|down|lower)\b", re.I)


def _kind(case: Case) -> str | None:
    return "revenue" if case.meta["finance"]["category"] == "corporate_earnings" else JUDGED.get(_family(case))


def _number(text: str) -> float | None:
    """The number of a copied value (``values.number``: of a range, its middle). A fall written in words
    is negative."""
    v = values.number(text)
    return -v if v is not None and v > 0 and _DOWN.search(text) else v


def month_name(month: str) -> str:
    return f"{calendar.month_name[int(month[5:7])]} {month[:4]}"


def judge_question(case: Case) -> dict | None:
    f, kind = case.meta["finance"], _kind(case)
    if kind is None:
        return None
    if kind == "revenue":
        return {"kind": kind, "company": f["entity"], "quarter_end": f["target_period"][-10:]}
    return {"kind": kind, "entity": f["entity"], "month": month_name(_month(case))}


def judge_reads(case: Case, title: str, text: str) -> bool:
    """A revenue document names the company."""
    names = COMPANY.get(_family(case).split("_")[0]) if _kind(case) == "revenue" else None
    return names is None or re.search(rf"\b(?:{names})\b", f"{title}\n{text}", re.I) is not None


def judge_value(case: Case, value: str) -> str | None:
    """The option of the figure the judge copied; None when it cannot be read as the series' figure."""
    kind, v = _kind(case), _number(value)
    if kind is None or v is None:
        return None
    if kind == "revenue":
        return _revenue_option(case, abs(v) / 1e9) if abs(v) >= 1e8 else None   # in dollars: no scale word, no revenue
    if kind == "change":
        return _option(case, v) if "%" in value or "percent" in value.lower() else None
    before = _previous(case)
    if kind == "jobs":   # the series is in thousands of jobs
        return _option(case, v / 1000 / before * 100) if abs(v) >= 1000 else None
    if re.search(r"\bbasis points?\b|\bbps?\b", value, re.I):
        v /= 100
    if before > 0 and v > 0:   # the series' unit: thousands apart, the level is near the one before
        v = next((v * 1000.0 ** k for k in range(-4, 5) if 0.5 <= v * 1000.0 ** k / before <= 2), None)
        if v is None:
            return None
    pct = "mode 'pct'" in case.resolution_criteria
    return _option(case, (v / before - 1) * 100 if pct else v - before)


# Series anybody can follow through the month: at its end the figure is known.
WATCHED = {f for f, kind in JUDGED.items() if kind == "price"} | {
    "fed_funds_monthly_change", "fed_balance_sheet_monthly_growth", "stl_financial_stress_monthly_change"}
# Statistics published once: the earliest day of the next month they usually come out (0: its first Friday).
USUAL = {"us_payroll_monthly_growth": 0, "us_unemployment_rate_change": 0, "us_cpi_monthly_change": 10,
         "us_core_cpi_monthly_change": 10, "us_retail_sales_monthly_growth": 14,
         "us_industrial_production_monthly_growth": 14, "us_housing_starts_monthly_growth": 16, "us_pce_price_monthly_change": 20}


@lru_cache(maxsize=1)
def earnings_dates() -> dict[str, dict[str, str]]:
    """company (as in ``family_id``) -> {end of the quarter: the day of its results}."""
    return yaml.safe_load((CHECKED_ROOT / "reference" / "earnings_dates" / "reform.yaml").read_text(encoding="utf-8"))


def _usual_day(family: str, month: str) -> str | None:
    if family not in USUAL:
        return None
    after = official.next_month(month)
    first_friday = 1 + (4 - date.fromisoformat(f"{after}-01").weekday()) % 7
    return f"{after}-{USUAL[family] or first_friday:02d}"


def earliest_outcome(case: Case) -> str | None:
    """The end of the period the figure is about."""
    if case.meta["finance"]["category"] == "corporate_earnings":
        return case.meta["finance"]["target_period"][-10:]
    month = _month(case)
    return f"{month}-{calendar.monthrange(int(month[:4]), int(month[5:7]))[1]}"


def known(case: Case) -> str | None:
    if case.meta["finance"]["category"] == "corporate_earnings":
        results = earnings_dates().get(_family(case).split("_")[0], {}).get(earliest_outcome(case))
        return min(case.t1, results or case.t1)
    family, days = _family(case), [case.t1]
    if family in WATCHED:
        days.append(earliest_outcome(case))
    event = kalshi.events().get((KALSHI.get(family, ""), _month(case)))
    if event:
        days.append(event["close"])
    if family in NOWCAST:
        n = official.nowcast(NOWCAST[family], _month(case))
        if n and n["released"]:
            days.append(n["released"])
    if len(days) == 1:   # no source for the day it came out
        days.append(_usual_day(family, _month(case)) or case.t1)
    return min(days)
