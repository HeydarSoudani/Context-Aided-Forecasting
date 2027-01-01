"""Stage release, step collect: per case, all its documents of the days stage relevance worked on (shared/pool/documents.py, chosen as there: by date,
of the copies one). Those an LLM judged are among them. The check (``labelled``) raises: what it finds would be a fault of stage
relevance, or articles that have changed since, not of the case.
"""

from dataset_creation.shared.pool.documents import Document, Pool, open_pool
from dataset_creation.pipeline import funnel
from dataset_creation.schema import Case
from dataset_creation.stages.release.work import Corpus, State
from dataset_creation.windows import before_t0
from utils import console
from utils.io import iter_jsonl


def labelled(row: dict, corpus: set[str]) -> None:
    """Raises when a document of a row of relevance.jsonl was not judged against each of its targets, or is not in the corpus of the case."""
    ids, targets, pairs = row["pool"], len(row["gold"]), row["info"]["pairs"]
    expected = sum(map(len, row["judged"].values())) if "judged" in row else len(ids) * targets
    if len(set(ids)) != len(ids) or pairs != expected:
        raise RuntimeError(f"{row['case_id']}: {pairs} judged pairs, but {len(ids)} documents and {targets} targets make {expected}")
    missing = sorted(set(ids) - corpus)
    if missing:
        raise RuntimeError(f"{row['case_id']}: {len(missing)} judged documents are not in its corpus ({missing[:3]}): were the articles read again? "
                           "Run corpus and relevance again")


def corpus_of(case: Case, documents: list[Document], pool: Pool, days: tuple[str, str]) -> Corpus:
    """What to save of the documents of a case: enough to put them together again from the store (read.py)."""
    own, taken = [d.doc_id for d in documents if d.source == "own"], {d.doc_id for d in documents if d.source != "own"}
    dates = [day for d in documents if (day := pool.docs[d.doc_id].available if d.source == "own" else d.date)]
    return Corpus(days if pool.news else None, own, [e.doc_id for e in pool.articles(*days) if e.doc_id not in taken],
                  len(documents) - len(own), min(dates, default=None), max(dates, default=None))


def run(ctx) -> State:
    cases, pool = ctx.read_input(), open_pool(ctx)
    state = State(ctx, ctx.cfg.get("release") or {}, cases, ctx.eligible(cases), pool.docs)
    judged = {row["case_id"]: row for row in iter_jsonl(ctx.paths.stage_file("relevance"))}
    ran_with = funnel.read(ctx.paths, "relevance")["config"]
    before, buffer = int(ran_with["days_before"]), int(ran_with["buffer_days"])
    kept: list[Case] = []
    once, several = set(), set()   # the documents of one case or more, of two or more
    bar = console.step_bar(len(state.eligible), "the documents before T0", unit="case")
    for case in state.eligible:
        if judged[case.case_id]["info"].get("failed"):
            state.exclude(case, "judge_failed")
        else:
            days = before_t0(case.t0, before, buffer)
            documents = pool.documents(case, *days)
            ids = {d.doc_id for d in documents}
            labelled(judged[case.case_id], ids)
            state.corpora[case.case_id] = corpus_of(case, documents, pool, days)
            gold = set(case.gold_doc_ids)
            state.shown.update((d.doc_id, ((pool.docs[d.doc_id].available if d.source == "own" else d.date) or "undated", d.title))
                               for d in documents if d.source == "own" or d.doc_id in gold)
            several |= once & ids
            once |= ids
            kept.append(case)
        bar.update(1)
    bar.close()
    state.documents, state.of_several = len(once), len(several)
    corpora = state.corpora.values()
    state.steps["collect"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.eligible), "with_corpus": sum(bool(c.own or c.articles) for c in corpora),
        "without_target": sum(c.meta["relevance"]["pre_t0"] == "no_target" for c in kept),
        "documents": state.documents, "case_document_pairs": sum(len(c.own) + c.articles for c in corpora),
        "judged_case_document_pairs": sum(len(judged[c.case_id]["pool"]) for c in kept),
        "days_before": ran_with["days_before"], "buffer_days": ran_with["buffer_days"], "progress": ctx.progress}
    return state
