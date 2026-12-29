"""Official published forecasts of US figures.

EIA Short-Term Energy Outlook: every month, the forecast of monthly average energy prices. Issues come
from the Wayback Machine's copy of the EIA archive (eia.gov refuses automated requests), saved in
data_raw/expectations/steo/<mmmyy>.xlsx. The workbook names the day the forecast was completed (a
Thursday); it is published the Tuesday after, the date of the expectation.

Cleveland Fed inflation nowcast: every working day, the expected monthly change of CPI, core CPI and PCE
prices, in one file (data_raw/expectations/cleveland_nowcast.json), with the published figure.
"""

import json
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from functools import lru_cache

from dataset_creation.external.expectations import ROOT
from utils import console
from utils.web import USER_AGENT, Throttle, fetch as get

STEO = ROOT / "steo"
STEO_URL = "https://www.eia.gov/outlooks/steo/archives/{issue}_base.xlsx"
STEO_SERIES = {"wti": ("WTIPUUS", 1), "brent": ("BREPUUS", 1), "henry_hub": ("NGHHUUS", 1),
               "gasoline": ("MGRARUS", 100), "diesel": ("DSRTUUS", 100)}   # (row of table 2, its units per dollar)
NOWCAST = ROOT / "cleveland_nowcast.json"
NOWCAST_URL = "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json"
NOWCAST_SERIES = {"cpi": "CPI Inflation", "core_cpi": "Core CPI Inflation", "pce": "PCE Inflation"}
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def issue_of(month: str) -> str:
    """"2025-06" -> "jun25"."""
    return f"{_MONTHS[int(month[5:7]) - 1]}{month[2:4]}"


def next_month(month: str) -> str:
    y, m = int(month[:4]), int(month[5:7])
    return f"{y + m // 12}-{m % 12 + 1:02d}"


@lru_cache(maxsize=None)
def steo(month: str) -> dict | None:
    """The issue of a month: {published, url, prices: {series: {"YYYY-MM": dollars}}}, else None."""
    path = STEO / f"{issue_of(month)}.xlsx"
    if not path.is_file():
        return None
    import openpyxl

    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True)["2tab"].iter_rows(values_only=True))
    completed = next((m.group(1) for r in rows[:6] for c in r[:1] if (m := re.search(r"([A-Z][a-z]+ \d{1,2}, \d{4})", str(c or "")))), None)
    years = next(r for r in rows if sum(isinstance(c, (int, float)) and 1990 < c < 2100 for c in r) >= 2)
    if completed is None:
        return None
    done = datetime.strptime(completed[:3] + completed[completed.index(" "):], "%b %d, %Y").date()   # "Augutst 3, 2023"
    first = next(i for i, c in enumerate(years) if isinstance(c, (int, float)))
    columns = {i: f"{int(years[first]) + (i - first) // 12}-{(i - first) % 12 + 1:02d}" for i in range(first, first + 72)}
    prices: dict[str, dict[str, float]] = {}
    for name, (code, per_dollar) in STEO_SERIES.items():
        row = next((r for r in rows if r and str(r[0] or "").strip() in (code, code + "_$")), None)
        if row:
            per_dollar = 1 if str(row[0]).strip().endswith("_$") else per_dollar   # in dollars since late 2024
            prices[name] = {m: float(row[i]) / per_dollar for i, m in columns.items()
                            if i < len(row) and isinstance(row[i], (int, float))}
    return {"published": (done + timedelta(days=(1 - done.weekday()) % 7 or 7)).isoformat(),
            "url": STEO_URL.format(issue=issue_of(month)), "prices": prices}


@lru_cache(maxsize=1)
def _nowcasts() -> dict[str, dict]:
    if not NOWCAST.is_file():
        return {}
    return {re.sub(r"-(\d)$", r"-0\1", c["chart"]["subcaption"]): c for c in json.loads(NOWCAST.read_text(encoding="utf-8-sig"))}


def nowcast(series: str, month: str) -> dict | None:
    """{days: [(day, expected monthly change in %)], actual, released}: the days before the figure came
    out; ``released`` the first day the file shows it."""
    chart = _nowcasts().get(month)
    if chart is None:
        return None
    labels = [c["label"] for c in chart["categories"][0]["category"] if c.get("vline") != "true"]
    days, year, last = [], int(month[:4]), None
    for label in labels:
        m, d = (int(x) for x in label.split("/"))
        if last is not None and m < last:
            year += 1
        last = m
        days.append(date(year, m, d).isoformat())
    data = {s["seriesname"]: [x.get("value") for x in s["data"]] for s in chart["dataset"]}
    expected = data.get(NOWCAST_SERIES[series]) or []
    actual = [(d, float(v)) for d, v in zip(days, data.get("Actual " + NOWCAST_SERIES[series]) or []) if v]
    released = actual[0][0] if actual else None
    points = [(d, float(v)) for d, v in zip(days, expected) if v and (released is None or d < released)]
    return {"days": points, "actual": actual[0][1] if actual else None, "released": released} if points else None


def fetch(months: set[str], say) -> dict:
    """The STEO issues of ``months`` not there yet, and the nowcast file (once)."""
    import requests

    session, counts = requests.Session(), defaultdict(int)
    session.headers["User-Agent"] = USER_AGENT
    if not NOWCAST.is_file():
        r, status = get(session, NOWCAST_URL, None)
        if r is None:
            counts["failed"] += 1
        else:
            NOWCAST.parent.mkdir(parents=True, exist_ok=True)
            NOWCAST.write_bytes(r.content)
            counts["nowcast"] += 1
    throttle = Throttle(1.0)
    STEO.mkdir(parents=True, exist_ok=True)
    todo = [m for m in sorted(months) if not (STEO / f"{issue_of(m)}.xlsx").is_file()]
    if len(todo) < len(months):
        counts["already_done"] += len(months) - len(todo)
    with console.step_bar(len(todo), "steo: monthly forecasts", unit="issue") as bar:
        for month in todo:
            # the capture nearest to the end of the next month: an issue does not change once published
            r, status = get(session, f"https://web.archive.org/web/{next_month(month).replace('-', '')}28id_/"
                            + STEO_URL.format(issue=issue_of(month)), throttle, tries=3)
            bar.update(1)
            if r is None or r.content[:2] != b"PK":
                absent = status == "gone"   # the archive answered and has no such issue: running again would not help
                say(f"steo {issue_of(month)}: " + ("not in the archive" if absent else f"not read ({status})"))
                counts["absent" if absent else "failed"] += 1
                continue
            (STEO / f"{issue_of(month)}.xlsx").write_bytes(r.content)
            counts["steo"] += 1
    steo.cache_clear()
    _nowcasts.cache_clear()
    return dict(counts)
