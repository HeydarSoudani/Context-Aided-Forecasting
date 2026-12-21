"""Stage reference for Dr-CiK: y_hat is an in-world forecast in the case's own documents.

Dr-CiK has no news and no documents after the forecast: the outcome is the future series itself.
So, unlike the other datasets:
  - candidates are the case's own documents only (no forecast-news selection), dated at most the
    forecast date (``question_start``, the end of the history; stage source dates them);
  - T0 is the forecast date (``fixed_t0``): the document counts of step t0 do not apply;
  - the question is put as a direction (``framing``): will the mean of the series over the forecast
    window be above, about the same as, or below its recent level? y_hat is the direction a document
    forecasts ("projected growth +5.2%" -> increase), y the direction the series took (``outcome``).

The direction of the series: the mean of the future values against the mean of the last
``prediction_length`` history values, in units of the standard deviation of the history:
above ``ts_band_std`` -> increase, below minus it -> decrease, else stable.

The documents that state such forecasts are mostly the dataset's distractors (confounders):
written to mislead, so a deviation is likely by construction. Report Dr-CiK apart (kind plan, a
synthetic in-world expectation).
"""

import json
import statistics

from dataset_creation.schema import Case

OPTIONS = ["increase", "stable", "decrease"]
USE_CORPUS = False


def latest_date(case: Case, cfg: dict) -> str | None:
    return case.question_start


def fixed_t0(case: Case) -> str | None:
    return case.question_start


def framing(case: Case) -> tuple[str, list[str], str]:
    n = (case.meta.get("task_metadata") or {}).get("prediction_length")
    return ("time_series", OPTIONS,
            "Answer with the direction the document expects: will the mean of the series over the forecast "
            f"window be above (increase), about the same as (stable) or below (decrease) its recent level "
            f"(the last {n or 'few'} values before the window)?")


def direction(history: list[float], future: list[float], band_std: float) -> str | None:
    if len(history) < 2 or not future:
        return None
    recent = history[-len(future):]
    sd = statistics.pstdev(history)
    if sd == 0:
        return "stable"
    z = (statistics.fmean(future) - statistics.fmean(recent)) / sd
    return "increase" if z > band_std else "decrease" if z < -band_std else "stable"


def outcome(case: Case, cfg: dict) -> str | None:
    try:
        future = [float(v) for v in json.loads(case.answer)]
        history = [float(v) for v in (case.meta.get("series") or {}).get("history_values") or []]
    except (ValueError, TypeError):
        return None
    return direction(history, future, float(cfg.get("ts_band_std", 0.5)))
