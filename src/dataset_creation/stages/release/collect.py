"""Stage release, step collect: per case, all its documents of the days stage relevance worked on (shared/pool/documents.py, chosen as there: by date,
of the copies one). Those an LLM judged are among them. The check (``labelled``) raises: what it finds would be a fault of stage
relevance, or articles that have changed since, not of the case.
"""

from dataset_creation.shared.pool.documents import Lookup, open_pool
from dataset_creation.pipeline import funnel
from dataset_creation.schema import Case
from dataset_creation.stages.release.work import State
from dataset_creation.windows import before_t0, days_between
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


def run(ctx) -> State:
    cases = ctx.read_input()
    state = State(ctx, ctx.cfg.get("release") or {}, cases, ctx.eligible(cases))
    judged = {row["case_id"]: row for row in iter_jsonl(ctx.paths.stage_file("relevance"))}
    ran_with = funnel.read(ctx.paths, "relevance")["config"]
    before, buffer = int(ran_with["days_before"]), int(ran_with["buffer_days"])
    kept: list[Case] = []
    bar, pool = console.step_bar(len(state.eligible), "the documents before T0", unit="case"), open_pool(ctx)
    for case in state.eligible:
        if judged[case.case_id]["info"].get("failed"):
            state.exclude(case, "judge_failed")
        else:
            documents = pool.documents(case, *before_t0(case.t0, before, buffer))
            labelled(judged[case.case_id], {d.doc_id for d in documents})
            state.docs[case.case_id] = [d.doc_id for d in documents]   # by date
            kept.append(case)
        bar.update(1)
    bar.close()
    wanted = {i for ids in state.docs.values() for i in ids}
    days = sorted({d for case in kept for d in days_between(*before_t0(case.t0, before, buffer))})
    state.lookup = Lookup(pool.docs, wanted, days)
    for i in sorted(wanted):
        state.about[i] = {k: v for k, v in state.lookup.row(i).items() if k != "content"}
    state.steps["collect"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.eligible), "with_corpus": sum(map(bool, state.docs.values())),
        "without_target": sum(c.meta["relevance"]["pre_t0"] == "no_target" for c in kept),
        "documents": len(wanted), "case_document_pairs": sum(map(len, state.docs.values())),
        "judged_case_document_pairs": sum(len(judged[c.case_id]["pool"]) for c in kept),
        "days_before": ran_with["days_before"], "buffer_days": ran_with["buffer_days"], "progress": ctx.progress}
    return state
