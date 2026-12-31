"""Forecast-Dojo (HF liqinye/Forecast-Dojo, CC BY 4.0; arXiv 2609.28876): 1,568 resolved Polymarket events.

One JSON row per event: the question with its criteria, the outcome that came true, three or more forecast dates
(all at least two days before the market closed) and the market's price of every outcome on each of them.

In stage questions:
  download   the two files of the release (splits train and eval);
  load       one case per event; no documents;
  complete   the daily prices of the events, from Polymarket (complete.py): three dates cannot show that the market was
             wrong for some days in a row. The release's news corpus is not hosted.

What the release gives us (checked 2026-12-28):
  - the price of every outcome on each forecast date. On at least one of them a favourite over 0.5 was not the outcome for
    354 events (on 140 of these on one date only);
  - NO documents, also none that reports the outcome: everything comes from forecast-news;
  - T1 is the day the market closed. It can be before the deadline in the question, and then it tells the outcome ("by
    December 31?" closed on December 4: yes), so it never goes into a text a model reads as the question;
  - ``start_date`` is the same day for all events (the start of the paper's retrieval window), not the day the market opened;
  - questions asked again and again (every week, every quarter), some with the same title: ``common.series_key`` of the question
    is the same for them;
  - 16 events that are also cases of WorldReasoner: ``meta.also_in`` (config: ``also_in_worldreasoner``).
"""

from utils.paths import RAW_ROOT

HF_REPO = "liqinye/Forecast-Dojo"
INFO = {"hf_repo": HF_REPO, "license": "CC BY 4.0", "paper": "arXiv:2609.28876"}
RAW = RAW_ROOT / "forecast_dojo"
