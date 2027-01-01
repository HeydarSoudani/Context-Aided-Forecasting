"""Stage release, step collect: per case, all its documents of the days stage relevance worked on (shared/pool/documents.py, chosen as there: by date,
of the copies one). Those an LLM judged are among them. The check (``labelled``) raises: what it finds would be a fault of stage
relevance, or articles that have changed since, not of the case.
"""

from dataset_creation.shared.pool.documents import Document, Pool, open_pool
from dataset_creation.pipeline import funnel
from dataset_creation.shared.passages import judged_documents
from dataset_creation.schema import Case
from dataset_creation.stages.release.work import Corpus, State
from dataset_creation.windows import before_t0
from utils import console
from utils.io import iter_jsonl


def labelled(case: Case, judged: list[str], corpus: set[str]) -> None:
    """Raises when a gold document of a case was not judged (relevance.jsonl and judge.jsonl are of different runs), or a judged one is not in
    its corpus."""
    unread = sorted(set(case.gold_doc_ids) - set(judged))
    if unread:
        raise RuntimeError(f"{case.case_id}: {len(unread)} gold documents are not among those judged ({unread[:3]}): relevance.jsonl and "
                           "judge.jsonl do not belong together. Run relevance again")
    missing = sorted(set(judged) - corpus)
    if missing:
        raise RuntimeError(f"{case.case_id}: {len(missing)} judged documents are not in its corpus ({missing[:3]}): were the articles read again? "
                           "Run corpus and relevance again")


def judged_of(ctx, cases: list[Case]) -> dict[str, list[str]]:
    """case_id -> the documents stage relevance judged, from its judge.jsonl: no row of a case without any, no file when there is none."""
    gold, file = {c.case_id: set(c.gold_doc_ids) for c in cases}, ctx.paths.judge_file("relevance")
    return {row["case_id"]: judged_documents(row["targets"], gold[row["case_id"]])
            for row in (iter_jsonl(file) if file.is_file() else ()) if row["case_id"] in gold}


def corpus_of(documents: list[Document], judged: list[str], pool: Pool, days: tuple[str, str]) -> Corpus:
    """What to save of the documents of a case: enough to put them together again from the store (read.py)."""
    own, taken = [d.doc_id for d in documents if d.source == "own"], {d.doc_id for d in documents if d.source != "own"}
    dates = [day for d in documents if (day := pool.docs[d.doc_id].available if d.source == "own" else d.date)]
    return Corpus(days if pool.news else None, own, [e.doc_id for e in pool.articles(*days) if e.doc_id not in taken],
                  len(documents) - len(own), min(dates, default=None), max(dates, default=None), judged)


def run(ctx) -> State:
    cases, pool = ctx.read_input(), open_pool(ctx)
    state = State(ctx, ctx.cfg.get("release") or {}, cases, ctx.eligible(cases), pool.docs)
    judged = judged_of(ctx, state.eligible)
    ran_with = funnel.read(ctx.paths, "relevance")["config"]
    before, buffer = int(ran_with["days_before"]), int(ran_with["buffer_days"])
    once, several = set(), set()   # the documents of one case or more, of two or more
    bar = console.step_bar(len(state.eligible), "the documents before T0", unit="case")
    for case in state.eligible:
        days, own_judged = before_t0(case.t0, before, buffer), judged.get(case.case_id, [])
        documents = pool.documents(case, *days)
        ids = {d.doc_id for d in documents}
        labelled(case, own_judged, ids)
        state.corpora[case.case_id] = corpus_of(documents, own_judged, pool, days)
        several |= once & ids
        once |= ids
        bar.update(1)
    bar.close()
    state.documents, state.of_several = len(once), len(several)
    corpora = state.corpora.values()
    state.steps["collect"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.eligible), "with_corpus": sum(bool(c.own or c.articles) for c in corpora),
        "without_target": sum(c.meta["relevance"]["pre_t0"] == "no_target" for c in state.eligible),
        "documents": state.documents, "case_document_pairs": sum(len(c.own) + c.articles for c in corpora),
        "judged_case_document_pairs": sum(len(c.judged) for c in corpora),
        "days_before": ran_with["days_before"], "buffer_days": ran_with["buffer_days"]}
    return state
