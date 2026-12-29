"""Stage questions, steps forecast-news and expectations: what the cases need from outside the releases, once for all datasets.

Forecast-news (``run_forecast_news``): the days of the external corpus the cases need, the union over all datasets with news
(``news.use``). Which days those are: ``Days.download`` of windows.py; the day the outcome became known is the dataset's
(``known`` of its reference module), so it is best asked once its markets are fetched.
Days already downloaded are skipped; days the repository does not have are remembered. Also
fetches the language-identification model the search needs. Without huggingface.co nothing is
fetched, and when the download fails the stage goes on with the days present: either way the
line says how many days are missing, and so does the funnel (``forecast_news.days_missing``).

It runs twice: before step complete for the datasets with documents, because that step first looks them up in
these days; and after step check for every case that can be used.

Expectations (``run_expectations``): what people expected, from outside records.

The prices of the markets matched to a case (experiments/configs/market_matches/<dataset>.yaml) and the official
forecasts and monthly markets a dataset asks for (``expectations_needed`` of its reference module),
into data_raw/expectations/ (``dataset_creation/external/expectations``). The rules of stage reference read them
from there. Resumable: what is there is skipped. An outside service that fails does not stop the
stage: the cases it concerns stay open in stage reference, and the next run asks again.
"""

from dataset_creation.external import forecast_news, language
from dataset_creation.external.expectations import fetch
from dataset_creation.schema import Case
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.windows import Days


def known_of(case: Case) -> str:
    """The day the outcome of a case became known, as far as it can be told now."""
    return Hooks.of(case.dataset).known(case) or case.t1


def days_of(cases: list[Case], cfg: dict) -> list[str]:
    """The days one dataset needs (none without news)."""
    if not cfg["news"].get("use", True):
        return []
    days = Days.of(cfg["articles"])
    return forecast_news.days_needed({days.download(known_of(c), c.t1) for c in cases if c.t1})


def window(cfg: dict) -> dict:
    """What decides a dataset's days (recorded with the stage's config)."""
    return {"use": cfg["news"].get("use", True), **Days.of(cfg["articles"]).as_dict()}


def run_forecast_news(needed: dict[str, list[str]], online: bool) -> tuple[dict[str, dict], str]:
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
        text += f"; DOWNLOAD FAILED ({error}): going on with the days present, run stage questions again"
    return metrics, text


def needed(cases: dict[str, list[Case]]) -> dict[str, set]:
    """What the datasets ask for: {"kalshi": (series, month) pairs, "steo": months}."""
    out: dict[str, set] = {"kalshi": set(), "steo": set()}
    for dataset, own in cases.items():
        hooks = Hooks.of(dataset)
        for case in own:
            for source, keys in hooks.expectations_needed(case).items():
                out[source].update(keys)
    return out


def run_expectations(cases: dict[str, list[Case]], say) -> tuple[dict, str]:
    """(the step's metrics, the line to print)."""
    try:
        found = fetch.run(cases, needed(cases), say)
        text = "; ".join(f"{k} {v}" for k, v in found.items() if isinstance(v, dict) and v) or "nothing needed"
        return found, text + ("" if found["finished"] else "; NOT finished: run again")
    except Exception as e:   # an outside service must not stop the stage; the cases concerned stay open
        found = {"error": f"{type(e).__name__}: {e}", "finished": False}
        return found, f"failed ({found['error']}); run again"
