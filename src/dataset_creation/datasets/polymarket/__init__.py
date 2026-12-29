"""Polymarket itself: resolved events, taken from its public API a batch at a time (``--source polymarket --limit N``).

Not a release: there is no fixed set of cases. Each run of stage questions adds N new questions to those drawn before.

In stage questions:
  retrieve   the closed events of the config's ``period`` and of the month after it, one file per day (events.py);
  filter     the rules an event must pass to be a question for us (events.py), then the draw: N of those on which the
             crowd was clearly wrong (a favourite of 0.6 or more) and whose outcome was known inside the period, in turns
             over the categories, with their daily prices (draw.py).
             Then a person says of each whether its miss can be explained (shared/question_checks.py);
  load       one case per event drawn so far; no documents: everything comes from forecast-news (questions.py).

In stage reference: y_hat is the clear favourite of the market (over 0.5), of every day; T0 is a day a wrong one had 0.6 or more (reference.py).

Files, in data_raw/polymarket/:
  events/<day>.json.gz   the events whose deadline is that day and that pass the rules, and how many did not, by rule
  prices.jsonl           the daily prices of every event looked at, also of those not drawn
  drawn.jsonl            the events drawn, in order, with their prices: the cases are those that fit the
                         rules of today (``draw.fits``). Delete it to start over
"""

from utils.paths import RAW_ROOT

INFO = {"api": "https://gamma-api.polymarket.com", "license": None, "note": "public API; not a published dataset"}
RAW = RAW_ROOT / "polymarket"
