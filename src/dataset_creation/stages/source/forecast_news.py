"""Stage source, step 3, forecast-news: the days of the external corpus the cases need.

Once for all datasets: the union of [T1 - window_before_days, T1 + window_after_days] over the
cases of every dataset with ``corpus.select: true`` (a dataset with synthetic dates asks for none).
Days already downloaded are skipped; days the repository does not have are remembered. Also
fetches the language-identification model stage corpus needs. Without internet nothing is
fetched and the line says how many days are missing.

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


def run(needed: dict[str, list[str]], online: bool) -> tuple[dict[str, dict], str]:
    """``needed``: dataset -> its days. Returns each dataset's metrics and the line to print."""
    days = sorted(set().union(*needed.values())) if needed else []
    fetched = forecast_news.download(days) if online and days else []
    if online and days:
        language.download()
    have, absent = set(forecast_news.local_days()), forecast_news.absent_days()
    missing = [d for d in days if d not in have and d not in absent]
    metrics = {dataset: {"days_needed": len(own), "days_present": sum(d in have for d in own),
                         "days_not_in_repository": sum(d in absent for d in own)}
               for dataset, own in needed.items() if own}
    text = f"{sum(d in have for d in days):,}/{len(days):,} days present"
    if days:
        text += f" ({days[0]} .. {days[-1]})"
    if fetched:
        text += f"; {len(fetched)} fetched now"
    if absent & set(days):
        text += f"; {len(absent & set(days))} not in the repository"
    if missing:
        text += f"; {len(missing)} MISSING" + ("" if online else " (no internet here: run on a node with internet)")
    return metrics, text
