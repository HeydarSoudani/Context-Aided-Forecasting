"""Stage causes, step prepare: the cases with a y_hat, how their miss is worded (``Hooks.miss``), and the
passages step extract reads.

They are documents of the case from the day the outcome became known (that of stage reference) to ``days_after`` later
(shared/pool/documents.py, the same for every stage): its own, also those the dataset marks as reporting the outcome, and of the usable
articles the best ones for the question and what came true (``query``; shared/search_space/select.py), or all with --search-space-reduction no. Neither
makes a passage one about the outcome: step extract gives a 0 to one that is not. A dataset can name other documents
(``Hooks.documents``: Dr-CiK).

The texts are read whole, a long one in parts (shared/passages.py).
"""

from dataset_creation.shared.pool.documents import Pool, open_pool
from dataset_creation.shared.leads import CAUSE, events_before, leads_of
from dataset_creation.shared.passages import passages_of
from dataset_creation.shared.search_space.select import Search, open_search
from dataset_creation.pipeline.funnel import quartiles
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.schema import Case
from dataset_creation.stages.causes.contract import Hooks, Miss, Passage
from dataset_creation.stages.causes.work import State, Work
from dataset_creation.windows import before_t0
from utils import console
from utils.normalize import shift


def query(case: Case, miss: Miss) -> str:
    """What the articles are searched for: the question and what came true. Not "Yes" or "No": BM25 would look for articles with the word
    "yes" in them (it leaves out "no")."""
    return case.question if miss.happened.strip().lower() in ("yes", "no") else f"{case.question} {miss.happened}"


def add_leads(w: Work, pool: Pool, search: Search, cfg: dict) -> None:
    """What the dataset's annotations give the steps select and link (dataset_creation/shared/leads.py)."""
    before, buffer = int(cfg["causes"]["days_before"]), int(cfg["relevance"]["buffer_days"])
    w.annotated = {i for x in leads_of(w.case, CAUSE) for i in x.doc_ids}
    w.events = events_before(w.case, before)
    if w.events:
        days = before_t0(w.case.t0, before, buffer)
        w.documents_before = len(pool.own(w.case, *days)) + search.at_most(pool.n_articles(*days))


def run(ctx, hooks: Hooks) -> State:
    cfg = ctx.cfg["causes"]
    cases = ctx.read_input()
    llm = ctx.cfg["llm"]
    extract = LLMCalls(ctx, llm)
    state = State(ctx, cfg, cases, ctx.eligible(cases), extract,
                  *(LLMCalls(ctx, llm | (cfg.get(f"{step}_llm") or {}), cache_of=extract) for step in ("select", "develop", "link")))
    bar, pool = console.step_bar(len(state.eligible), "the documents after the outcome", unit="case"), open_pool(ctx)
    search = open_search(ctx)
    for case in state.eligible:
        known, miss = case.meta["reference"]["outcome_known_date"], hooks.miss(case)
        documents = hooks.documents(case, pool.docs)
        if documents is None:
            days = known, shift(known, int(cfg["days_after"]))
            documents = search.select(case, pool.documents(case, *days, outcome=True), query(case, miss), *days)
        state.works.append(Work(case, miss, known, passages_of(documents, Passage)))
        add_leads(state.works[-1], pool, search, ctx.cfg)
        bar.update(1)
    bar.close()
    search.save()
    found = [{p.doc_id: p.source for p in w.passages} for w in state.works]
    state.steps["prepare"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.eligible), "search": search.report(),
        "documents": {"own": sum(s != "corpus" for f in found for s in f.values()), "articles": sum(s == "corpus" for f in found for s in f.values())},
        "documents_per_case": quartiles([len(f) for f in found]),
        "passages": sum(len(w.passages) for w in state.works),
        "cases_without_passage": sum(not w.passages for w in state.works),
        **({"leads": {"cases_with_annotated_causes": sum(bool(w.annotated) for w in state.works),
                      "cases_with_events": sum(bool(w.events) for w in state.works),
                      "events": sum(len(w.events) for w in state.works)}} if any(w.annotated or w.events for w in state.works) else {}),
        "progress": ctx.progress}
    return state
