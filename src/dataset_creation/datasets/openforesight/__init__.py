"""OpenForesight (HF nikhilchandak/OpenForesight, MIT; arXiv 2512.25070), the question set of FutureSim.

Questions generated from news articles; one parquet file per split. Fields used:
qid, question_title, background, resolution_criteria, answer, answer_type,
question_start_date, resolution_date, and the source article (url, article_title,
article_maintext, article_publish_date, article_download_date, news_source).

In stage questions:
  download   the parquet file of each split in the config (``datasets.openforesight.splits``);
  load       one case per question, one document per source article;
  complete   nothing: the release is complete.

What the release gives us (checked 2026-12-16 on aljazeera2026Q1, futureSim2026Q2, test):
  - answers are entity strings (names, places, teams), so the deviation is categorical;
  - no reference prediction: y_hat must come from the reference stage;
  - the source article is published at or after resolution and states the outcome: its
    role is "outcome" (input of the causes stage, never part of a pre-T0 pool);
  - only the ``test`` split carries retrieved articles inside ``prompt``; the 2026 splits
    have none (prompt == prompt_without_retrieval), so pre-T0 documents come from forecast-news.
"""

from utils.paths import RAW_ROOT

HF_REPO = "nikhilchandak/OpenForesight"
INFO = {"hf_repo": HF_REPO, "license": "MIT", "paper": "arXiv:2512.25070"}
RAW = RAW_ROOT / "openforesight"
