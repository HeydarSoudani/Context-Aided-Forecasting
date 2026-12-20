"""Stage source, step 3, forecast-news: the days of the external corpus the cases need.

Once for all datasets: the union of [T1 - window_before_days, T1 + window_after_days] over the
cases of every dataset with ``corpus.select: true`` (a dataset with synthetic dates asks for none).
Days already downloaded are skipped; days the repository does not have are remembered. Also
fetches the language-identification model stage corpus needs. Without huggingface.co nothing is
fetched, and when the download fails the stage goes on with the days present: either way the
line says how many days are missing, and so does the funnel (``forecast_news.days_missing``).

It runs here, before step complete, because that step first looks a dataset's documents up in
these days; and so that every download of the pipeline is in stage source.
"""

from dataset_creation.corpora import forecast_news, language
from dataset_creation.schema import Case


def days_of(cases: list[Case], cfg: dict) -> list[str]:
    """The days one dataset needs (none unless it selects from forecast-news)."""
    corpus = cfg["corpus"]
    if "forecast_news" not in (corpus.get("external") or []) or not corpus.get("select", True):
        return []
    return forecast_news.days_needed([c.t1 for c in cases if c.t1], corpus["window_before_days"],
                                     corpus["window_after_days"])


def window(cfg: dict) -> dict:
    """What decides a dataset's days (recorded with the stage's config)."""
    return {k: cfg["corpus"].get(k) for k in ("external", "select", "window_before_days", "window_after_days")}


def run(needed: dict[str, list[str]], online: bool) -> tuple[dict[str, dict], str]:
    """``needed``: dataset -> its days; ``online``: huggingface.co answers. Returns each dataset's
    metrics and the line to print."""
    days = sorted(set().union(*needed.values())) if needed else []
    fetched, error = [], ""
    if online and days:
        try:
            fetched = forecast_news.download(days)
            language.download()
        except Exception as e:   # the days present are still usable: say so and go on
            error = f"{type(e).__name__}: {e}"
    have, absent = set(forecast_news.local_days()), forecast_news.absent_days()
    missing = {d for d in days if d not in have and d not in absent}
    metrics = {dataset: {"days_needed": len(own), "days_present": sum(d in have for d in own),
                         "days_not_in_repository": sum(d in absent for d in own),
                         "days_missing": sum(d in missing for d in own)}
               for dataset, own in needed.items() if own}
    text = f"{sum(d in have for d in days):,}/{len(days):,} days present"
    if days:
        text += f" ({days[0]} .. {days[-1]})"
    if fetched:
        text += f"; {len(fetched)} fetched now"
    if absent & set(days):
        text += f"; {len(absent & set(days))} not in the repository"
    if missing:
        text += f"; {len(missing)} MISSING" + ("" if online else " (huggingface.co is not reachable from here)")
    if error:
        text += f"; DOWNLOAD FAILED ({error}): going on with the days present, run stage source again"
    return metrics, text
