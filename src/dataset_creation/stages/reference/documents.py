"""Stage reference, step documents: what the judge will read is brought here, for the cases that need an LLM. No LLM is called.
Stage corpus ran before and brought all of it, so there is normally nothing left to download or store: the step adds what is still
missing, when a download failed then.

  news      the days of forecast-news it reads are downloaded (``days_of``: from ``days_before`` before the outcome was known to
            the last day the judge may read, ``latest_date`` of contract.py)
  texts     the text of the case's own documents of these days that a release names by URL only (datasets/<name>/texts.py;
            WorldReasoner, ReFoRM), looked up in the news and fetched from the web. Saved in data_raw/<name>/recovered/, as stage
            corpus does; only those never tried on the web: trying again those that failed is stage corpus's. Its time: ``reference.texts`` of the config; what does not fit is left for the next run
  store     the usable articles of these days are stored (external/news.py, shared/pool/store.py), for every stage and dataset

Which of them the judge reads is chosen later (step passages, judge.py). When every case is decided by the rules
(the markets), or kept from an earlier run, nothing is downloaded. News only for a dataset that has some (``news.use``): not for
Dr-CiK, whose documents are its own.

GPU nodes have no internet, and need none: stage corpus has left everything ready, also the search index. A case with a day that is still not here
(``missing_days``) is not read: it would be judged on a part of its documents, and that result kept. It goes on waiting.
"""

from dataclasses import replace

from dataset_creation.external import forecast_news, news
from dataset_creation.external.recovery import step
from dataset_creation.schema import Case
from dataset_creation.shared.pool import store
from dataset_creation.stages.corpus import contract as corpus
from dataset_creation.stages.reference.work import State, Work
from utils import console, web
from utils.normalize import shift


def days_of(state: State, w: Work) -> tuple[str, str | None]:
    """The first and the last day of the documents the judge reads for a case."""
    return shift(w.known, -int(state.cfg["days_before"])), state.hooks.latest_date(w.case, state.cfg, w.known)


def missing_days(first: str, last: str, here: dict[str, bool], absent: set[str]) -> list[str]:
    """The days of forecast-news from ``first`` to ``last`` that are not stored, without those the corpus does not have (``absent``).
    ``here``: day -> is it stored, filled as days are asked for."""
    out = []
    for day in forecast_news.days_between(first, last):
        if day not in here:
            here[day] = store.lookup_file(day).is_file()
        if not here[day] and day not in absent:
            out.append(day)
    return out


def to_recover(state: State, w: Work) -> Case:
    """The case with only the documents whose text is worth fetching: those the judge reads."""
    first, last = days_of(state, w)

    def wanted(ref) -> bool:
        day = state.docs[ref.doc_id].available if ref.doc_id in state.docs else None
        return ref.role in state.cfg["own_roles"] and day is not None and first <= day <= last
    return replace(w.case, docs=[r for r in w.case.docs if wanted(r)])


def recover(state: State, now: list[Work]) -> str | None:
    """The texts, into the loaded documents; the line to print."""
    dataset, module = state.ctx.dataset, corpus.texts(state.ctx.dataset)
    if module is None:
        return None
    cases, docs, online = [to_recover(state, w) for w in now], list(state.docs.values()), web.online() if now else None
    if online is None or not online.any:
        module.apply(cases, docs)
        return None if online is None else "not fetched, no internet here: those of an earlier run are used"
    options = step.options(module, state.ctx.cfg["corpus"].get("texts")) | {"retry_passes": 0}
    return step.run(dataset, "reference", module, options, cases, docs, online, step.budget(state.cfg.get("texts") or {}))[1]


def run(state: State) -> None:
    dataset, cfg = state.ctx.dataset, state.ctx.cfg["news"]
    counts = state.steps["documents"] = {}
    now = [w for w in state.todo if w.waiting and not w.held]   # nothing is fetched for those over the limit
    if not now:
        counts["fetched"] = "nothing: no case waits for an LLM"
        return
    use, days = cfg.get("use", True), []
    if use:   # first: the texts are looked up in these days
        days = forecast_news.days_needed(span for w in now if (span := days_of(state, w))[0] <= span[1])
        found, said = forecast_news.fetch({dataset: days})
        console.line(dataset, f"forecast-news: {said}")
        counts["forecast_news"] = found.get(dataset)
    if (said := recover(state, now)) is not None:
        counts["texts"] = said
    counts["articles"] = news.fill(days, news.options(state.ctx.cfg), int(cfg.get("workers", news.WORKERS)), store.stored, store.write_day) \
        if use else "none: this dataset has no news"
