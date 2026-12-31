"""Stage corpus, step collect: per case, the documents stage relevance judged, from its rows (relevance.jsonl). The
checks (``all_judged``, ``in_window``) raise: what they find would be a fault of stage relevance, not of the case.
"""

from dataset_creation.shared.pool.documents import Lookup
from dataset_creation.pipeline import funnel
from dataset_creation.schema import Case
from dataset_creation.stages.corpus.work import State
from dataset_creation.windows import before_t0, days_between
from utils.io import iter_jsonl


def all_judged(row: dict) -> None:
    """Raises when a document of a row of relevance.jsonl was not judged against every target, or is a copy of another."""
    ids, targets, pairs = row["pool"], len(row["gold"]), row["info"]["pairs"]
    if len(set(ids)) != len(ids) or pairs != len(ids) * targets:
        raise RuntimeError(f"{row['case_id']}: {pairs} judged pairs, but {len(ids)} documents and {targets} targets")
    copies = {c for of_one in row["copies"].values() for c in of_one} & set(ids)
    if copies:
        raise RuntimeError(f"{row['case_id']}: judged, and also a copy of a gold document: {sorted(copies)[:3]}")


def in_window(case: Case, ids: list[str], about: dict[str, dict], before: int, buffer: int) -> None:
    """Raises when a document is from outside the days stage relevance judges."""
    first, last = before_t0(case.t0, before, buffer)
    wrong = [i for i in ids if not about[i]["available_by_design"] and not first <= (about[i]["date"] or "") <= last]
    if wrong:
        raise RuntimeError(f"{case.case_id}: {len(wrong)} documents are not from {first} .. {last}: {wrong[:3]}")


def run(ctx) -> State:
    cases = ctx.read_input()
    state = State(ctx, ctx.cfg.get("corpus") or {}, cases, ctx.eligible(cases))
    judged = {row["case_id"]: row for row in iter_jsonl(ctx.paths.stage_file("relevance"))}
    ran_with = funnel.read(ctx.paths, "relevance")["config"]
    kept = []
    for case in state.eligible:
        if judged[case.case_id]["info"].get("failed"):
            state.exclude(case, "judge_failed")
        else:
            all_judged(judged[case.case_id])
            kept.append(case)
    wanted = {i for case in kept for i in judged[case.case_id]["pool"]}
    before, buffer = int(ran_with["days_before"]), int(ran_with["buffer_days"])
    days = sorted({d for case in kept for d in days_between(*before_t0(case.t0, before, buffer))})
    state.lookup = Lookup(ctx.read_documents(), wanted, days)
    missing = [i for i in wanted if i not in state.lookup]
    if missing:
        raise RuntimeError(f"{ctx.dataset}: {len(missing)} judged documents are not stored (the articles were read again): run articles and relevance again")
    for i in sorted(wanted):
        state.about[i] = {k: v for k, v in state.lookup.row(i).items() if k != "content"}
    for case in kept:
        ids = judged[case.case_id]["pool"]
        in_window(case, ids, state.about, before, buffer)
        state.docs[case.case_id] = sorted(ids, key=lambda i: (state.about[i]["date"] or "", i))
    state.steps["collect"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.eligible), "with_corpus": sum(map(bool, state.docs.values())),
        "without_target": sum(c.meta["relevance"]["pre_t0"] == "no_target" for c in kept),
        "documents": len(wanted), "case_document_pairs": sum(map(len, state.docs.values())),
        "days_before": ran_with["days_before"], "buffer_days": ran_with["buffer_days"], "progress": ctx.progress}
    return state
