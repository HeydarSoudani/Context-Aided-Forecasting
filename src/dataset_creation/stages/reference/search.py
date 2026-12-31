"""Stage reference, step search: what the judge may find y_hat in, for the cases that need an LLM. No LLM is called here.

  news      the days of forecast-news it needs are downloaded
  texts     the text of the case's own documents that a release names by URL only (datasets/<name>/texts.py; WorldReasoner, ReFoRM), looked up in
            the news and fetched from the web: those the judge may read (``to_recover``). Saved in data_raw/<name>/recovered/, where stage
            articles finds it too. Its time: ``reference.texts`` of the config; what does not fit is left for the next run
  search    by topic (external/news_search.py): for each case the best articles on its question from ``days_before`` before the outcome
            was known to the last day the judge may read (``latest_date`` of contract.py). They serve to find y_hat only and are never the
            corpus of a case, which stage articles makes for the cases that pass this stage. A question that the prompt words anew
            (ReFoRM: "which range will the monthly VIX change fall into") is searched in those words

When every case is decided by the rules (the markets), or kept from an earlier run, nothing is downloaded. News only for a dataset that has
some (``news.use``): not for Dr-CiK, whose documents are its own. What was found is in data_build/1_reference/<dataset>/search/, a
file per month; a later run searches for its new cases only.

GPU nodes have no internet: run the stage first with --llm-backend none on a node that has it. That run leaves everything
ready, and the cases wait for the LLM; the next one, with the LLM, uses what is there.

An article that is a copy of one of the case's own documents (same URL, or same text) is left out: the own one is read, or
it is an outcome document and must not be. Of an own document without a date the article stays, with its date.
"""

from dataclasses import replace

from dataset_creation.external import forecast_news, news_search
from dataset_creation.external.lookup import text_key, url_key
from dataset_creation.external.news_search import CaseWindow, Search
from dataset_creation.external.recovery import step
from dataset_creation.schema import Case, Doc
from dataset_creation.shared.pool.store import Articles, rows_with_place, search_dir
from dataset_creation.stages.articles import contract as articles
from dataset_creation.stages.reference import judge
from dataset_creation.stages.reference.work import State, Work
from utils import console, web
from utils.normalize import shift


def windows(state: State) -> list[CaseWindow]:
    """Of every case that needs an LLM, also those kept from an earlier run: a month no case needs is deleted."""
    out = []
    for w in (w for w in state.todo if w.asked is not None):
        last = state.hooks.latest_date(w.case, state.cfg, w.known)
        query = judge.reworded(state, w) or news_search.query_of(w.case)
        out.append(CaseWindow(w.case.case_id, query, shift(w.known, -int(state.cfg["days_before"])), last))
    return [x for x in out if x.start <= x.end]


def to_recover(state: State, w: Work) -> Case:
    """The case with only the documents whose text is worth fetching: of the roles the judge reads, and dated where a statement
    still counts for a day that can be T0 (``view_days`` before the first one)."""
    first = shift(w.known, -int(state.cfg["days_before"]) - int(state.cfg["view_days"]))
    last = state.hooks.latest_date(w.case, state.cfg, w.known)

    def wanted(ref) -> bool:
        day = state.docs[ref.doc_id].available if ref.doc_id in state.docs else None
        return ref.role in state.cfg["own_roles"] and day is not None and first <= day <= last
    return replace(w.case, docs=[r for r in w.case.docs if wanted(r)])


def recover(state: State, now: list[Work]) -> str | None:
    """The texts, into the loaded documents; the line to print."""
    dataset, module = state.ctx.dataset, articles.texts(state.ctx.dataset)
    if module is None:
        return None
    cases, docs, online = [to_recover(state, w) for w in now], list(state.docs.values()), web.online() if now else None
    if online is None or not online.any:
        module.apply(cases, docs)
        return None if online is None else "not fetched, no internet here: those of an earlier run are used"
    options = step.options(module, state.ctx.cfg["articles"].get("texts"))
    return step.run(dataset, "reference", module, options, cases, docs, online, step.budget(state.cfg.get("texts") or {}))[1]


def keys(url: str, text: str) -> set[str]:
    return {k for k in (url_key(url), text_key(text)) if k}


def own_keys(case: Case, docs: dict[str, Doc]) -> set[str]:
    """The keys (URL, text) of the case's own documents that have a date, and of its outcome documents."""
    own = [(r.role, docs[r.doc_id]) for r in case.docs if r.doc_id in docs]
    return {k for role, d in own if d.available or role == "outcome" for k in keys(d.url, d.text)}


def read(files, cases: list[Case], docs: dict[str, Doc]) -> tuple[Articles, int]:
    """(the articles found for ``cases``, how many (case, article) pairs were copies of an own document)."""
    own, out, copies = {c.case_id: own_keys(c, docs) for c in cases}, Articles(), 0
    for row, entry in rows_with_place(files):
        mine = None
        for case_id, _, score in row["selected_by"]:
            if case_id not in own:
                continue
            mine = keys(row["url"], row["content"]) if mine is None else mine
            if mine & own[case_id]:
                copies += 1
                continue
            out.of.setdefault(case_id, []).append([row["id"], row["date"], score])
            out.index[row["id"]] = entry
    return out, copies


def run(state: State) -> None:
    dataset, news = state.ctx.dataset, state.ctx.cfg["news"]
    state.articles, counts = Articles(), {}
    state.steps["search"] = counts
    waiting = [w for w in state.todo if w.waiting]
    now = [w for w in waiting if not w.held]   # nothing is fetched for those over the limit
    if not waiting:
        counts["searched"] = "no: no case waits for an LLM"
        return
    use, wanted = news.get("use", True), windows(state)
    if use:   # first: the texts are looked up in these days
        ids = {w.case.case_id for w in now}
        days, said = forecast_news.fetch({dataset: forecast_news.days_needed((x.start, x.end) for x in wanted if x.case_id in ids)})
        console.line(dataset, f"forecast-news: {said}")
        counts["forecast_news"] = days.get(dataset)
    if (said := recover(state, now)) is not None:
        counts["texts"] = said
    if not use:
        counts["searched"] = "no: this dataset has no news"
        return
    search = Search(search_dir(dataset), news_search.options(state.ctx.cfg))
    found = search.run(wanted, int(news.get("workers", news_search.WORKERS)))
    state.articles, copies = read(search.files(wanted), [w.case for w in waiting], state.docs)
    counts.update(searched="yes", **found, cases_with_articles=len(state.articles.of), copies_of_own_left_out=copies)
