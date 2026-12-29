"""Stage reference, step search: the articles of forecast-news in which the judge may find what was expected.

Only with --judge: the rules need no news. (Of ReFoRM the rule on company guidance also reads what is found here.)

There is no pool yet: stage articles makes it for the cases that pass this stage. So the judge downloads the days it needs and has a search of its own, by
topic (external/news_search.py): for each case the best articles on its question from ``days_before`` before the outcome was
known to the last day the judge may read (``latest_date`` of contract.py). They serve to find y_hat only and are never the
corpus of a case.

Only for a dataset the judge is asked about, and one with news (``news.use``): not for the markets, whose prices say what was
expected, nor for Dr-CiK, whose documents are its own. Kept in data_build/1_reference/<dataset>/search/, a file per month; a
later run searches for its new cases only. It needs no LLM, so a first run with --judge --llm-backend none, on a node with
internet, leaves it ready.

The text of own documents that a release withholds is fetched by stage articles, for the cases with a T0: here the judge reads what was
recovered before (datasets/<name>/texts.py, ``apply``), and nothing is fetched.

An article that is a copy of one of the case's own documents (same URL, or same text) is left out: the own one is read, or
it is an outcome document and must not be. Of an own document without a date the article stays, with its date.
"""

from dataset_creation.external import forecast_news, news_search
from dataset_creation.external.lookup import text_key, url_key
from dataset_creation.external.news_search import CaseWindow, Search
from dataset_creation.schema import Case, Doc
from dataset_creation.shared.pool.store import Articles, rows_with_place, search_dir
from dataset_creation.stages.articles import contract as articles
from dataset_creation.stages.reference import judge
from dataset_creation.stages.reference.work import State
from utils import console
from utils.normalize import shift


def windows(state: State) -> list[CaseWindow]:
    out = []
    for w in state.todo:
        last = state.hooks.latest_date(w.case, state.cfg, w.known)
        out.append(CaseWindow(w.case.case_id, news_search.query_of(w.case), shift(w.known, -int(state.cfg["days_before"])), last))
    return [x for x in out if x.start <= x.end]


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
    state.articles = Articles()
    if not state.cfg.get("judge"):
        state.steps["search"] = {"searched": "no: rules only (--judge)"}
        return
    if (texts := articles.texts(dataset)) is not None:
        texts.apply([w.case for w in state.todo], list(state.docs.values()))
    if not news.get("use", True) or dataset not in judge.PROMPTS:
        state.steps["search"] = {"searched": "no: " + ("this dataset has no news" if not news.get("use", True) else "no judge is asked about this dataset")}
        return
    search, wanted = Search(search_dir(dataset), news_search.options(state.ctx.cfg)), windows(state)
    days, said = forecast_news.fetch({dataset: forecast_news.days_needed((w.start, w.end) for w in wanted)})
    console.line(dataset, f"forecast-news: {said}")
    found = search.run(wanted, int(news.get("workers", news_search.WORKERS)))
    state.articles, copies = read(search.files(wanted), [w.case for w in state.todo], state.docs)
    state.steps["search"] = {"searched": "yes", "forecast_news": days.get(dataset), **found, "cases_with_articles": len(state.articles.of), "copies_of_own_left_out": copies}
