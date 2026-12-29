"""WorldReasoner v2.1 (gated HF cyzus/worldreasoner-v2.1, CC BY-NC; arXiv 2606.11816), in data_raw/worldreasoner/.

274 resolved questions with hindsight event graphs.

In stage questions:
  download   the gated HF release (needs an HF login with access);
  load       the questions, their events and causal links, and every article of their pools
             (URL, date; no text);
  complete   the wording and the daily prices of the 88 Polymarket questions (``complete.py``, ``polymarket.py``).
In stage articles, for the cases with a T0:
  texts      the article text, fetched again and verified against the release's hashes (``texts.py``, ``spans.py``).

What the release gives us (checked 2026-12-17):
  - NO article text: only URLs, dates and hashes. A document has text only once ``texts``
    has recovered it (``meta.recovery``: verdict and share of the authors' text recovered).
    ``meta.wayback`` holds the release's own capture verdict.
  - 88 Polymarket questions have no question text, context, criteria or options
    ("redistribution basis pending"); their ids carry the Polymarket market id (72) or
    event id (16, multi-outcome).
  - no question date: ``question_start`` is the earliest simulated forecast date before the
    resolution (all simulated dates are in ``meta``).
  - documents of key events are role "supporting"; the rest of the pool is "unlabelled".
  - the release's manifest says REDUCED_DRAFT_NOT_CLEARED_FOR_PUBLICATION.
"""

from utils.paths import RAW_ROOT

INFO = {"hf_repo": "cyzus/worldreasoner-v2.1", "license": "CC BY-NC", "paper": "arXiv:2606.11816"}
RAW = RAW_ROOT / "worldreasoner"
OUT = RAW / "recovered"   # what ``texts`` recovered: articles.jsonl, log.jsonl; and ``complete``: markets.jsonl, prices.jsonl
