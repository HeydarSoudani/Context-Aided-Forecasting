"""Dr-CiK (HF ServiceNow/Dr-CiK, CC BY 4.0; github.com/ServiceNow/Dr-CiK; arXiv 2605.27904), in data_raw/drcik/.

279 time-series forecasting tasks, each with its own documents: supporting ones that
carry the context a forecaster needs, and distractors of five subtypes.

In stage questions:
  download   LICENSE, task_source_map.csv and Dr-CiK_public.tar.gz from the HF repo; the archive
             is unpacked (Dr-CiK_public/: tasks/, documents/, benchmark_manifest.json);
  load       one case per task, with its documents and their roles;
  complete   nothing to fetch (the answers of the 80 human tasks are withheld for good); every
             document gets a date: its header's, else the forecast date (complete.py).

What the release gives us (checked 2026-12-17):
  - no question in words: a history, a horizon and a description of the series. The
    question is written here from a fixed template; of the series the history's values are kept, not their times;
  - the answer is the future series (a JSON list). It is public for the 199 synthetic
    tasks (split dev) and withheld for the 80 human tasks (split test): empty answer;
  - the documents are synthetic and undated. The benchmark gives them to the forecaster
    at forecast time, so they are ``available_by_design``; step complete dates them (complete.py); the forecast time
    (``question_start``) is the last timestamp of the history;
  - ``gt_evidence`` lists the statements a forecaster has to find (public tasks only).
"""

from utils.paths import RAW_ROOT

HF_REPO = "ServiceNow/Dr-CiK"
INFO = {"hf_repo": HF_REPO, "repo": "github.com/ServiceNow/Dr-CiK", "license": "CC BY 4.0 (data_raw/drcik/LICENSE)",
        "paper": "arXiv:2605.27904"}
RAW = RAW_ROOT / "drcik"
